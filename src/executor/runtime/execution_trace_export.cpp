#include "runtime/execution_trace.hpp"

extern "C" {
#include "utils/dsa.h"
#include "miscadmin.h"
#include "storage/fd.h"
#include "utils/elog.h"
#include "utils/memutils.h"
}

#include "common/exec_runtime_config.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/memory.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/plan_publication.hpp"

namespace pg_yaap {
namespace pipeline {

namespace {

/* Stream buffer size for JSON file export (avoids large memory allocations). */
static constexpr size_t   kJsonWriteBufferBytes = 64u * 1024u;
/* Dedicated synthetic PID for the Pipeline Scheduler timeline track in Perfetto. */
static constexpr int32_t  kSchedulerTrackPid    = 1;
/* Dedicated TIDs for Slot 0 (Leader) so leader_participates never collides with Worker tid=0/1/2. */
static constexpr int32_t  kLeaderQueryTid       = 100;
static constexpr int32_t  kLeaderWaitTid        = 101;
static constexpr size_t   kWaitKindCount        = static_cast<size_t>(YaapTraceWaitKind::COUNT);

static inline uint64_t
RelativeNs(uint64_t now_ns, uint64_t origin_ns) noexcept
{
	return now_ns >= origin_ns ? (now_ns - origin_ns) : 0u;
}

/* ---- Bounded buffered file writer for O(1)-memory Chrome JSON export ---- */

class BufferedFdWriter {
public:
	explicit BufferedFdWriter(int fd) : fd_(fd) {}

	bool Ok() const noexcept { return ok_; }
	int SavedErrno() const noexcept { return saved_errno_; }

	void WriteBytes(const char *data, size_t len) noexcept
	{
		if (!ok_ || len == 0)
			return;
		if (len >= sizeof(buf_) - used_)
		{
			if (!Flush())
				return;
			if (len >= sizeof(buf_))
			{
				WriteAll(data, len);
				return;
			}
		}
		std::memcpy(buf_ + used_, data, len);
		used_ += len;
	}

	void WriteStr(const char *s) noexcept
	{
		WriteBytes(s, std::strlen(s));
	}

	void WriteChar(char c) noexcept
	{
		if (!ok_)
			return;
		if (used_ == sizeof(buf_) && !Flush())
			return;
		buf_[used_++] = c;
	}
	__attribute__((format(printf, 2, 3)))
	void Printf(const char *fmt, ...) noexcept
	{
		if (!ok_)
			return;
		char tmp[1024];
		va_list ap;
		va_start(ap, fmt);
		int n = std::vsnprintf(tmp, sizeof(tmp), fmt, ap);
		va_end(ap);
		if (n <= 0)
			return;
		const size_t len = static_cast<size_t>(n) < sizeof(tmp)
			? static_cast<size_t>(n)
			: (sizeof(tmp) - 1u);
		WriteBytes(tmp, len);
	}

	bool Flush() noexcept
	{
		if (!ok_)
			return false;
		if (used_ == 0)
			return true;
		const bool written = WriteAll(buf_, used_);
		used_ = 0;
		return written;
	}

private:
	bool WriteAll(const char *data, size_t len) noexcept
	{
		size_t off = 0;
		while (off < len)
		{
			ssize_t n = ::write(fd_, data + off, len - off);
			if (n < 0)
			{
				if (errno == EINTR)
					continue;
				ok_ = false;
				saved_errno_ = errno;
				return false;
			}
			if (n == 0)
			{
				ok_ = false;
				saved_errno_ = EIO;
				return false;
			}
			off += static_cast<size_t>(n);
		}
		return true;
	}

	int    fd_;
	size_t used_ = 0;
	bool   ok_ = true;
	int    saved_errno_ = 0;
	char   buf_[kJsonWriteBufferBytes];
};

static const char *
TraceModeName(YaapTraceLevel mode) noexcept
{
	switch (mode)
	{
		case YaapTraceLevel::BASIC:  return "basic";
		case YaapTraceLevel::DETAIL: return "detail";
		case YaapTraceLevel::OFF:
		default:                     return "off";
	}
}

static const char *
CategoryName(uint32_t cat) noexcept
{
	switch (static_cast<YaapTraceCategory>(cat))
	{
		case YaapTraceCategory::EXECUTION: return "execution";
		case YaapTraceCategory::SCHEDULER: return "scheduler";
		case YaapTraceCategory::IO:        return "io";
		case YaapTraceCategory::MEMORY:    return "memory";
		case YaapTraceCategory::SYNC:      return "sync";
	}
	return "other";
}

static const char *
WaitKindKeyName(YaapTraceWaitKind kind) noexcept
{
	switch (kind)
	{
		case YaapTraceWaitKind::SPILL_WRITE:                return "spill_write";
		case YaapTraceWaitKind::SPILL_READ:                 return "spill_read";
		case YaapTraceWaitKind::SPILL_PREFETCH:             return "spill_prefetch";
		case YaapTraceWaitKind::MEMORY_EVICT:               return "memory_evict";
		case YaapTraceWaitKind::SEGMENT_RELOAD:             return "segment_reload";
		case YaapTraceWaitKind::MEMORY_RESERVATION_BACKOFF: return "memory_reservation_backoff";
		case YaapTraceWaitKind::LWLOCK_CONTENDED:           return "lwlock_contended";
		case YaapTraceWaitKind::OUTPUT_RING_BACKPRESSURE:   return "output_ring_backpressure";
		case YaapTraceWaitKind::EPOCH_BARRIER:              return "epoch_barrier";
		case YaapTraceWaitKind::NONE:
		case YaapTraceWaitKind::COUNT:
		default:                                            return "unknown";
	}
}

static const char *
WaitKindDisplayName(YaapTraceWaitKind kind) noexcept
{
	switch (kind)
	{
		case YaapTraceWaitKind::SPILL_WRITE:                return "Wait: Spill Write";
		case YaapTraceWaitKind::SPILL_READ:                 return "Wait: Spill Read";
		case YaapTraceWaitKind::SPILL_PREFETCH:             return "Wait: Spill Prefetch";
		case YaapTraceWaitKind::MEMORY_EVICT:               return "Wait: Memory Evict";
		case YaapTraceWaitKind::SEGMENT_RELOAD:             return "Wait: Segment Reload";
		case YaapTraceWaitKind::MEMORY_RESERVATION_BACKOFF: return "Wait: Memory Backoff";
		case YaapTraceWaitKind::LWLOCK_CONTENDED:           return "Wait: LWLock Contended";
		case YaapTraceWaitKind::OUTPUT_RING_BACKPRESSURE:   return "Wait: Output Ring Backpressure";
		case YaapTraceWaitKind::EPOCH_BARRIER:              return "Wait: Epoch Barrier";
		case YaapTraceWaitKind::NONE:
		case YaapTraceWaitKind::COUNT:
		default:                                            return "Wait: Unknown";
	}
}

static const char *
LockSiteName(uint64_t site_raw) noexcept
{
	switch (static_cast<YaapTraceLockSite>(site_raw))
	{
		case YaapTraceLockSite::OUTPUT_SINK:              return "output_sink";
		case YaapTraceLockSite::HASH_AGGREGATE:           return "hash_aggregate";
		case YaapTraceLockSite::HASH_AGGREGATE_PARTITION: return "hash_aggregate_partition";
		case YaapTraceLockSite::HASH_JOIN:                return "hash_join";
		case YaapTraceLockSite::CROSS_PRODUCT:            return "cross_product";
		case YaapTraceLockSite::RANGE_JOIN:               return "range_join";
		case YaapTraceLockSite::ORDER:                    return "order";
		case YaapTraceLockSite::TOP_N:                    return "top_n";
		case YaapTraceLockSite::UNKNOWN:
		default:                                          return "unknown";
	}
}

static const char *
TaskKindName(uint8_t kind) noexcept
{
	return EventActionName(static_cast<EventAction>(kind));
}

static const char *
TaskOutcomeName(YaapTraceTaskOutcome outcome) noexcept
{
	switch (outcome)
	{
		case YaapTraceTaskOutcome::OK:        return "ok";
		case YaapTraceTaskOutcome::FAILED:    return "error";
		case YaapTraceTaskOutcome::CANCELLED: return "cancelled";
	}
	return "unknown";
}

static const char *
OpKindShortName(OpKind kind) noexcept
{
	switch (kind)
	{
		case OpKind::SEQ_SCAN:               return "SEQ_SCAN";
		case OpKind::BITMAP_HEAP_SCAN:       return "BITMAP_HEAP_SCAN";
		case OpKind::INDEX_SCAN:             return "INDEX_SCAN";
		case OpKind::INDEX_ONLY_SCAN:        return "INDEX_ONLY_SCAN";
		case OpKind::DUMMY_SCAN:             return "DUMMY_SCAN";
		case OpKind::VALUES_SCAN:            return "VALUES_SCAN";
		case OpKind::DELIM_SCAN:             return "DELIM_SCAN";
		case OpKind::MATERIALIZE:            return "MATERIALIZE";
		case OpKind::HASH_AGGREGATE:         return "HASH_AGGREGATE";
		case OpKind::PERFECT_HASH_AGGREGATE: return "PERFECT_HASH_AGGREGATE";
		case OpKind::HASH_JOIN:              return "HASH_JOIN";
		case OpKind::HASH_JOIN_PROBE:        return "HASH_JOIN_PROBE";
		case OpKind::HASH_JOIN_SOURCE:       return "HASH_JOIN_SOURCE";
		case OpKind::CROSS_PRODUCT:          return "CROSS_PRODUCT";
		case OpKind::RANGE_JOIN:             return "RANGE_JOIN";
		case OpKind::ORDER:                  return "ORDER";
		case OpKind::TOP_N:                  return "TOP_N";
		case OpKind::OUTPUT:                 return "OUTPUT";
		case OpKind::FILTER:                 return "FILTER";
		case OpKind::LIMIT:                  return "LIMIT";
		case OpKind::EXPAND_ROWS:            return "EXPAND_ROWS";
		case OpKind::PROJECTION:             return "PROJECTION";
		case OpKind::WINDOW:                 return "WINDOW";
		case OpKind::STREAMING_WINDOW:       return "STREAMING_WINDOW";
		case OpKind::HEAP_FETCH:             return "HEAP_FETCH";
	}
	return "OP";
}

static void
FormatPipelineDesc(PipelineSharedControl *control,
                   dsa_area *dsa,
                   uint32_t pipeline_id,
                   char *out,
                   size_t out_size) noexcept
{
	if (control == nullptr || dsa == nullptr ||
		!DsaPointerIsValid(control->plan_image_root) ||
		control->plan_image_bytes < sizeof(CompiledPlanHeader))
	{
		std::snprintf(out, out_size, "Pipeline %u", pipeline_id);
		return;
	}
	const auto *raw_base = static_cast<const uint8_t *>(
		dsa_get_address(dsa, control->plan_image_root));
	if (raw_base == nullptr)
	{
		std::snprintf(out, out_size, "Pipeline %u", pipeline_id);
		return;
	}
	const void *plan_base = raw_base + control->plan_image_align_pad;
	const uint32_t plan_bytes = control->plan_image_bytes;
	const auto *hdr = static_cast<const CompiledPlanHeader *>(plan_base);
	const uint64_t pipelines_end = static_cast<uint64_t>(hdr->pipelines.byte_offset) +
		static_cast<uint64_t>(hdr->pipelines.count) * sizeof(PipelineSpec);
	const uint64_t stages_end = static_cast<uint64_t>(hdr->stages.byte_offset) +
		static_cast<uint64_t>(hdr->stages.count) * sizeof(OpDescriptor);
	if (hdr->magic != yaap::core::kCompiledPlanMagic ||
		hdr->total_bytes != plan_bytes ||
		pipeline_id >= hdr->pipelines.count ||
		pipelines_end > plan_bytes ||
		stages_end > plan_bytes)
	{
		std::snprintf(out, out_size, "Pipeline %u", pipeline_id);
		return;
	}
	const auto *pipelines = reinterpret_cast<const PipelineSpec *>(
		static_cast<const uint8_t *>(plan_base) + hdr->pipelines.byte_offset);
	const PipelineSpec &ps = pipelines[pipeline_id];
	if (ps.stage_count == 0 ||
		ps.stage_offset > hdr->stages.count ||
		ps.stage_count > hdr->stages.count - ps.stage_offset)
	{
		std::snprintf(out, out_size, "Pipeline %u", pipeline_id);
		return;
	}
	const auto *stages = reinterpret_cast<const OpDescriptor *>(
		static_cast<const uint8_t *>(plan_base) + hdr->stages.byte_offset);
	std::snprintf(out, out_size, "%s -> %s",
	              OpKindShortName(stages[ps.stage_offset].kind),
	              OpKindShortName(stages[ps.stage_offset + ps.stage_count - 1].kind));
}

static void
EmitCommaIfNeeded(BufferedFdWriter &w, bool &first) noexcept
{
	if (!first)
		w.WriteChar(',');
	first = false;
}

static int32_t
DisplayPidForSlot(const YaapTraceBufferHeader *hdr, uint32_t slot, int32_t leader_pid) noexcept
{
	if (hdr->pid > 0)
		return hdr->pid;
	if (slot == 0 && leader_pid > 0)
		return leader_pid;
	return 1000000 + static_cast<int32_t>(slot);
}

static inline void
EmitDurationCpuFields(BufferedFdWriter &w, const YaapTraceEvent &ev) noexcept
{
	if ((ev.flags & YAAP_TRACE_FLAG_HAS_CPU_TIME) != 0)
	{
		const uint64_t clamped_cpu = std::min(ev.cpu_duration_ns, ev.duration_ns);
		const double tts_us  = static_cast<double>(ev.cpu_timestamp_ns) / 1000.0;
		const double tdur_us = static_cast<double>(clamped_cpu) / 1000.0;
		w.Printf(",\"tts\":%.3f,\"tdur\":%.3f", tts_us, tdur_us);
	}
}

static inline void
EmitDurationArgsTiming(BufferedFdWriter &w, const YaapTraceEvent &ev) noexcept
{
	w.Printf(",\"wall_time_ns\":%llu", static_cast<unsigned long long>(ev.duration_ns));
	if ((ev.flags & YAAP_TRACE_FLAG_HAS_CPU_TIME) != 0)
	{
		const uint64_t clamped_cpu = std::min(ev.cpu_duration_ns, ev.duration_ns);
		const uint64_t off_cpu = ev.duration_ns - clamped_cpu;
		const double on_cpu_pct = ev.duration_ns > 0
			? (100.0 * static_cast<double>(clamped_cpu) / static_cast<double>(ev.duration_ns))
			: 0.0;
		w.Printf(",\"cpu_time_ns\":%llu,\"off_cpu_time_ns\":%llu,\"on_cpu_pct\":%.2f",
		         static_cast<unsigned long long>(clamped_cpu),
		         static_cast<unsigned long long>(off_cpu),
		         on_cpu_pct);
	}
}

/* ---- Offline per-process & per-pipeline profiling aggregation ---- */

struct ProcessProfileStats {
	uint32_t slot = 0;
	int32_t  worker_id = LEADER_WORKER_INDEX;
	int32_t  os_pid = 0;
	bool     active = false;
	uint64_t task_wall_ns = 0;
	uint64_t task_cpu_ns = 0;
	uint64_t idle_wall_ns = 0;
	uint64_t top_level_emit_cpu_ns = 0;
	uint64_t query_exec_cpu_ns = 0;
	uint64_t rusage_user_ns = 0;
	uint64_t rusage_sys_ns = 0;
	uint64_t voluntary_ctxt_switches = 0;
	uint64_t involuntary_ctxt_switches = 0;
	uint64_t minor_page_faults = 0;
	uint64_t major_page_faults = 0;
};

struct PipelineProfileStats {
	uint32_t pipeline_id = 0;
	bool     seen = false;
	uint64_t task_count = 0;
	uint64_t task_wall_ns = 0;
	uint64_t task_cpu_ns = 0;
	uint64_t compute_cpu_ns = 0;
	uint64_t wait_cpu_ns = 0;
	uint64_t unattributed_off_cpu_ns = 0;
	std::array<uint64_t, kWaitKindCount> wait_off_cpu_by_kind_ns{};
};

struct WaitInterval {
	uint64_t start_ns;
	uint64_t end_ns;
	uint64_t duration_ns;
	uint64_t cpu_ns;
	uint64_t event_idx;
	uint32_t pipeline_id;
	uint32_t wait_kind;
	uint64_t excl_wall_ns;
	uint64_t excl_cpu_ns;
};

static void
AttributeSlotTasksAndWaits(const YaapTraceEvent *events,
                           uint64_t count,
                           ProcessProfileStats &proc_stats,
                           PgVector<PipelineProfileStats> &pipeline_stats)
{
	PgVector<uint64_t> task_indices;
	PgVector<uint64_t> emit_indices;
	PgVector<WaitInterval> all_waits;

	for (uint64_t i = 0; i < count; ++i)
	{
		const YaapTraceEvent &ev = events[i];
		const auto etype = static_cast<YaapTraceEventType>(ev.event_type);
		const uint64_t clamped_cpu = (ev.flags & YAAP_TRACE_FLAG_HAS_CPU_TIME) != 0
			? std::min(ev.cpu_duration_ns, ev.duration_ns)
			: 0u;

		if (etype == YaapTraceEventType::TASK_EXECUTE)
		{
			task_indices.push_back(i);
			proc_stats.task_wall_ns += ev.duration_ns;
			proc_stats.task_cpu_ns += clamped_cpu;
		}
		else if (etype == YaapTraceEventType::WORKER_IDLE)
		{
			proc_stats.idle_wall_ns += ev.duration_ns;
		}
		else if (etype == YaapTraceEventType::OUTPUT_EMIT)
		{
			emit_indices.push_back(i);
		}
		else if (etype == YaapTraceEventType::QUERY_EXECUTE)
		{
			proc_stats.query_exec_cpu_ns += clamped_cpu;
		}
		else if (etype == YaapTraceEventType::WAIT_EVENT)
		{
			WaitInterval wi{};
			wi.start_ns     = ev.timestamp_ns;
			wi.end_ns       = ev.timestamp_ns + ev.duration_ns;
			wi.duration_ns  = ev.duration_ns;
			wi.cpu_ns       = clamped_cpu;
			wi.event_idx    = i;
			wi.pipeline_id  = ev.pipeline_id;
			wi.wait_kind    = ev.wait_kind;
			wi.excl_wall_ns = ev.duration_ns;
			wi.excl_cpu_ns  = clamped_cpu;
			all_waits.push_back(wi);
		}
	}

	/*
	 * Count only top-level OUTPUT_EMIT intervals (those not enclosed inside a
	 * TASK_EXECUTE on the same slot) so EmitChunkDirect / poll_leader_hook
	 * drains are never double-counted with TASK_EXECUTE CPU, while standalone
	 * leader ring drains on either Slot 0 or a leader-participating Worker slot
	 * are always included.
	 */
	for (uint64_t eidx : emit_indices)
	{
		const YaapTraceEvent &em = events[eidx];
		const uint64_t es = em.timestamp_ns;
		const uint64_t ee = em.timestamp_ns + em.duration_ns;
		const uint64_t ec = (em.flags & YAAP_TRACE_FLAG_HAS_CPU_TIME) != 0
			? std::min(em.cpu_duration_ns, em.duration_ns)
			: 0u;
		bool nested_in_task = false;
		for (uint64_t tidx : task_indices)
		{
			const YaapTraceEvent &tk = events[tidx];
			if (tk.timestamp_ns <= es && ee <= tk.timestamp_ns + tk.duration_ns &&
				eidx < tidx)
			{
				nested_in_task = true;
				break;
			}
		}
		if (!nested_in_task)
			proc_stats.top_level_emit_cpu_ns += ec;
	}

	if (task_indices.empty())
		return;

	/*
	 * Sort wait intervals by (start asc, duration desc, event_idx desc) so any
	 * enclosing outer wait always precedes its nested inner waits—even when
	 * outer and inner land on the exact same coarse clock tick (identical start
	 * and duration), where the outer wait finishes later (larger event_idx).
	 */
	std::sort(all_waits.begin(), all_waits.end(),
	          [](const WaitInterval &a, const WaitInterval &b) {
		          if (a.start_ns != b.start_ns)
			          return a.start_ns < b.start_ns;
		          if (a.duration_ns != b.duration_ns)
			          return a.duration_ns > b.duration_ns;
		          return a.event_idx > b.event_idx;
	          });

	PgVector<WaitInterval> task_waits;
	PgVector<size_t> parent_stack;

	for (uint64_t idx : task_indices)
	{
		const YaapTraceEvent &t = events[idx];
		const uint64_t s_t = t.timestamp_ns;
		const uint64_t e_t = t.timestamp_ns + t.duration_ns;
		const uint64_t w_t = t.duration_ns;
		const uint64_t c_t = (t.flags & YAAP_TRACE_FLAG_HAS_CPU_TIME) != 0
			? std::min(t.cpu_duration_ns, w_t)
			: 0u;
		const uint64_t off_cpu_budget = w_t - c_t;

		if (t.pipeline_id == YAAP_TRACE_INVALID_ID)
			continue;

		if (t.pipeline_id >= pipeline_stats.size())
		{
			const size_t old_sz = pipeline_stats.size();
			pipeline_stats.resize(static_cast<size_t>(t.pipeline_id) + 1u);
			for (size_t p = old_sz; p < pipeline_stats.size(); ++p)
				pipeline_stats[p].pipeline_id = static_cast<uint32_t>(p);
		}

		PipelineProfileStats &ps = pipeline_stats[t.pipeline_id];
		ps.seen = true;
		ps.task_count += 1;
		ps.task_wall_ns += w_t;
		ps.task_cpu_ns += c_t;

		/* Collect all wait intervals contained within [s_t, e_t]. */
		task_waits.clear();
		auto it = std::lower_bound(all_waits.begin(), all_waits.end(), s_t,
		                           [](const WaitInterval &wi, uint64_t val) {
			                           return wi.start_ns < val;
		                           });
		for (; it != all_waits.end() && it->start_ns <= e_t; ++it)
		{
			if (it->end_ns <= e_t &&
				(it->pipeline_id == YAAP_TRACE_INVALID_ID || it->pipeline_id == t.pipeline_id))
			{
				WaitInterval copy = *it;
				copy.excl_wall_ns = copy.duration_ns;
				copy.excl_cpu_ns  = copy.cpu_ns;
				task_waits.push_back(copy);
			}
		}

		/*
		 * Build nesting tree on a stack to subtract child wait durations from
		 * their immediate enclosing parent wait (offline exclusive attribution).
		 */
		parent_stack.clear();
		for (size_t i = 0; i < task_waits.size(); ++i)
		{
			while (!parent_stack.empty() &&
				   task_waits[parent_stack.back()].end_ns <= task_waits[i].start_ns)
			{
				parent_stack.pop_back();
			}
			if (!parent_stack.empty())
			{
				WaitInterval &parent = task_waits[parent_stack.back()];
				parent.excl_wall_ns = parent.excl_wall_ns >= task_waits[i].duration_ns
					? (parent.excl_wall_ns - task_waits[i].duration_ns) : 0u;
				parent.excl_cpu_ns = parent.excl_cpu_ns >= task_waits[i].cpu_ns
					? (parent.excl_cpu_ns - task_waits[i].cpu_ns) : 0u;
			}
			parent_stack.push_back(i);
		}

		uint64_t sum_wait_cpu = 0;
		uint64_t sum_wait_off = 0;
		std::array<uint64_t, kWaitKindCount> raw_wait_off_by_kind{};

		for (const WaitInterval &wi : task_waits)
		{
			const uint64_t ec = std::min(wi.excl_cpu_ns, wi.excl_wall_ns);
			const uint64_t eo = wi.excl_wall_ns - ec;
			sum_wait_cpu += ec;
			sum_wait_off += eo;
			const size_t k = wi.wait_kind < kWaitKindCount ? wi.wait_kind : 0u;
			raw_wait_off_by_kind[k] += eo;
		}

		const uint64_t wait_cpu = std::min(sum_wait_cpu, c_t);
		const uint64_t compute_cpu = c_t - wait_cpu;
		ps.wait_cpu_ns += wait_cpu;
		ps.compute_cpu_ns += compute_cpu;

		if (sum_wait_off <= off_cpu_budget)
		{
			for (size_t k = 0; k < kWaitKindCount; ++k)
				ps.wait_off_cpu_by_kind_ns[k] += raw_wait_off_by_kind[k];
			ps.unattributed_off_cpu_ns += (off_cpu_budget - sum_wait_off);
		}
		else
		{
			/* Cap minor outer-vs-inner clock skew to preserve exact wall-time sum invariant. */
			uint64_t remaining = off_cpu_budget;
			for (size_t k = 0; k < kWaitKindCount && remaining > 0; ++k)
			{
				const uint64_t take = std::min(raw_wait_off_by_kind[k], remaining);
				ps.wait_off_cpu_by_kind_ns[k] += take;
				remaining -= take;
			}
		}
	}
}

static void
EmitChromeEvent(BufferedFdWriter &w,
                bool &first,
                const YaapTraceEvent &ev,
                uint32_t slot,
                int32_t slot_pid,
                int32_t worker_id) noexcept
{
	const double ts_us  = static_cast<double>(ev.timestamp_ns) / 1000.0;
	const double dur_us = static_cast<double>(ev.duration_ns) / 1000.0;
	const char  *cat    = CategoryName(ev.category);

	EmitCommaIfNeeded(w, first);

	switch (static_cast<YaapTraceEventType>(ev.event_type))
	{
		case YaapTraceEventType::QUERY_EXECUTE:
			w.Printf("{\"name\":\"Query Execute\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f",
			         cat, slot_pid, kLeaderQueryTid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d", worker_id, slot_pid);
			EmitDurationArgsTiming(w, ev);
			w.WriteStr("}}");
			break;

		case YaapTraceEventType::OUTPUT_EMIT:
			w.Printf("{\"name\":\"Output Emit\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f",
			         cat, slot_pid, kLeaderQueryTid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d", worker_id, slot_pid);
			EmitDurationArgsTiming(w, ev);
			w.WriteStr("}}");
			break;

		case YaapTraceEventType::LEADER_WAIT:
		{
			const char *wait_name =
				(ev.arg == static_cast<uint64_t>(YaapTraceLeaderWaitKind::WORKER_READY))
				? "Leader Wait Workers Ready"
				: "Leader Wait Event DAG";
			w.Printf("{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f",
			         wait_name, cat, slot_pid, kLeaderWaitTid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d", worker_id, slot_pid);
			EmitDurationArgsTiming(w, ev);
			w.WriteStr("}}");
			break;
		}

		case YaapTraceEventType::WORKER_START:
			w.Printf("{\"name\":\"Worker Start\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":0,\"ts\":%.3f,"
			         "\"args\":{\"worker_id\":%d,\"os_pid\":%d}}",
			         cat, slot_pid, ts_us, worker_id, slot_pid);
			break;

		case YaapTraceEventType::WORKER_EXIT:
			w.Printf("{\"name\":\"Worker Exit\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":0,\"ts\":%.3f,"
			         "\"args\":{\"worker_id\":%d,\"os_pid\":%d,\"abnormal\":%s}}",
			         cat, slot_pid, ts_us, worker_id, slot_pid,
			         ev.arg != 0 ? "true" : "false");
			break;

		case YaapTraceEventType::WORKER_IDLE:
			w.Printf("{\"name\":\"Worker Idle\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":1,\"ts\":%.3f,\"dur\":%.3f",
			         cat, slot_pid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d", worker_id, slot_pid);
			EmitDurationArgsTiming(w, ev);
			w.WriteStr("}}");
			break;

		case YaapTraceEventType::PIPELINE_READY:
			w.Printf("{\"name\":\"Pipeline %u Ready\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":%u,\"ts\":%.3f,"
			         "\"args\":{\"pipeline_id\":%u,\"emitter_worker_id\":%d,\"emitter_os_pid\":%d}}",
			         ev.pipeline_id, cat, kSchedulerTrackPid, ev.pipeline_id, ts_us,
			         ev.pipeline_id, worker_id, slot_pid);
			break;

		case YaapTraceEventType::PIPELINE_SCHEDULE:
			w.Printf("{\"name\":\"Pipeline %u Schedule\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":%u,\"ts\":%.3f,"
			         "\"args\":{\"pipeline_id\":%u,\"task_count\":%llu,\"emitter_worker_id\":%d,\"emitter_os_pid\":%d}}",
			         ev.pipeline_id, cat, kSchedulerTrackPid, ev.pipeline_id, ts_us,
			         ev.pipeline_id, static_cast<unsigned long long>(ev.arg), worker_id, slot_pid);
			break;

		case YaapTraceEventType::PIPELINE_FINISH:
			w.Printf("{\"name\":\"Pipeline %u Finish\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":%u,\"ts\":%.3f,"
			         "\"args\":{\"pipeline_id\":%u,\"emitter_worker_id\":%d,\"emitter_os_pid\":%d}}",
			         ev.pipeline_id, cat, kSchedulerTrackPid, ev.pipeline_id, ts_us,
			         ev.pipeline_id, worker_id, slot_pid);
			break;

		case YaapTraceEventType::EVENT_SCHEDULE:
		{
			const uint8_t kind = YaapTraceUnpackEventKind(ev.arg);
			const uint32_t task_count = YaapTraceUnpackEventTaskCount(ev.arg);
			w.Printf("{\"name\":\"Event %u Schedule (%s)\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":%u,\"ts\":%.3f,"
			         "\"args\":{\"pipeline_id\":%u,\"event_id\":%u,\"task_kind\":\"%s\","
			         "\"task_count\":%u,\"emitter_worker_id\":%d,\"emitter_os_pid\":%d}}",
			         ev.task_id, TaskKindName(kind), cat, kSchedulerTrackPid, ev.pipeline_id, ts_us,
			         ev.pipeline_id, ev.task_id, TaskKindName(kind),
			         task_count, worker_id, slot_pid);
			break;
		}

		case YaapTraceEventType::EVENT_FINISH:
		{
			const uint8_t kind = YaapTraceUnpackEventKind(ev.arg);
			w.Printf("{\"name\":\"Event %u Finish (%s)\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":%u,\"ts\":%.3f,"
			         "\"args\":{\"pipeline_id\":%u,\"event_id\":%u,\"task_kind\":\"%s\","
			         "\"emitter_worker_id\":%d,\"emitter_os_pid\":%d}}",
			         ev.task_id, TaskKindName(kind), cat, kSchedulerTrackPid, ev.pipeline_id, ts_us,
			         ev.pipeline_id, ev.task_id, TaskKindName(kind),
			         worker_id, slot_pid);
			break;
		}

		case YaapTraceEventType::TASK_ENQUEUE:
		{
			const uint32_t event_id = YaapTraceUnpackTaskEventId(ev.arg);
			const uint8_t kind = YaapTraceUnpackTaskKind(ev.arg);
			const uint32_t part = YaapTraceUnpackTaskPartitionId(ev.arg);
			w.Printf("{\"name\":\"Enqueue P%u %s T%u\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":2,\"ts\":%.3f,"
			         "\"args\":{\"worker_id\":%d,\"os_pid\":%d,\"pipeline_id\":%u,"
			         "\"task_id\":%u,\"event_id\":%u,\"task_kind\":\"%s\"",
			         ev.pipeline_id, TaskKindName(kind), ev.task_id, cat, slot_pid, ts_us,
			         worker_id, slot_pid, ev.pipeline_id, ev.task_id, event_id, TaskKindName(kind));
			if (part != YAAP_TRACE_INVALID_ID)
				w.Printf(",\"partition_id\":%u", part);
			w.WriteStr("}}");
			break;
		}

		case YaapTraceEventType::TASK_DEQUEUE:
		{
			const uint32_t event_id = YaapTraceUnpackTaskEventId(ev.arg);
			const uint8_t kind = YaapTraceUnpackTaskKind(ev.arg);
			const uint32_t part = YaapTraceUnpackTaskPartitionId(ev.arg);
			w.Printf("{\"name\":\"Dequeue P%u %s T%u\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":2,\"ts\":%.3f,"
			         "\"args\":{\"worker_id\":%d,\"os_pid\":%d,\"pipeline_id\":%u,"
			         "\"task_id\":%u,\"event_id\":%u,\"task_kind\":\"%s\"",
			         ev.pipeline_id, TaskKindName(kind), ev.task_id, cat, slot_pid, ts_us,
			         worker_id, slot_pid, ev.pipeline_id, ev.task_id, event_id, TaskKindName(kind));
			if (part != YAAP_TRACE_INVALID_ID)
				w.Printf(",\"partition_id\":%u", part);
			w.WriteStr("}}");
			break;
		}

		case YaapTraceEventType::TASK_EXECUTE:
		{
			const uint32_t event_id = YaapTraceUnpackTaskEventId(ev.arg);
			const uint8_t kind = YaapTraceUnpackTaskKind(ev.arg);
			const YaapTraceTaskOutcome outcome = YaapTraceUnpackTaskOutcome(ev.arg);
			const uint32_t part = YaapTraceUnpackTaskPartitionId(ev.arg);
			w.Printf("{\"name\":\"Pipeline %u / %s / Task %u\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":0,\"ts\":%.3f,\"dur\":%.3f",
			         ev.pipeline_id, TaskKindName(kind), ev.task_id, cat,
			         slot_pid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d,\"pipeline_id\":%u,"
			         "\"task_id\":%u,\"event_id\":%u,\"task_kind\":\"%s\","
			         "\"outcome\":\"%s\"",
			         worker_id, slot_pid, ev.pipeline_id, ev.task_id, event_id,
			         TaskKindName(kind), TaskOutcomeName(outcome));
			EmitDurationArgsTiming(w, ev);
			if (part != YAAP_TRACE_INVALID_ID)
				w.Printf(",\"partition_id\":%u", part);
			w.WriteStr("}}");
			break;
		}

		case YaapTraceEventType::WAIT_EVENT:
		{
			const auto wk = static_cast<YaapTraceWaitKind>(ev.wait_kind);
			const int32_t tid = (slot == 0 || wk == YaapTraceWaitKind::EPOCH_BARRIER) ? kLeaderQueryTid : 0;
			w.Printf("{\"name\":\"%s\",\"cat\":\"%s\",\"ph\":\"X\","
			         "\"pid\":%d,\"tid\":%d,\"ts\":%.3f,\"dur\":%.3f",
			         WaitKindDisplayName(wk), cat, slot_pid, tid, ts_us, dur_us);
			EmitDurationCpuFields(w, ev);
			w.Printf(",\"args\":{\"worker_id\":%d,\"os_pid\":%d,\"wait_kind\":\"%s\"",
			         worker_id, slot_pid, WaitKindKeyName(wk));
			if (ev.pipeline_id != YAAP_TRACE_INVALID_ID)
				w.Printf(",\"pipeline_id\":%u", ev.pipeline_id);
			if (ev.task_id != YAAP_TRACE_INVALID_ID)
				w.Printf(",\"task_id\":%u", ev.task_id);
			if (wk == YaapTraceWaitKind::LWLOCK_CONTENDED)
				w.Printf(",\"lock_site\":\"%s\"", LockSiteName(ev.arg));
			else if (wk == YaapTraceWaitKind::OUTPUT_RING_BACKPRESSURE)
				w.Printf(",\"slot_count\":%llu", static_cast<unsigned long long>(ev.arg));
			else if (wk == YaapTraceWaitKind::EPOCH_BARRIER)
				w.Printf(",\"epoch\":%llu", static_cast<unsigned long long>(ev.arg));
			else
				w.Printf(",\"bytes\":%llu", static_cast<unsigned long long>(ev.arg));
			EmitDurationArgsTiming(w, ev);
			w.WriteStr("}}");
			break;
		}

		default:
			w.Printf("{\"name\":\"Unknown(%u)\",\"cat\":\"%s\",\"ph\":\"i\",\"s\":\"t\","
			         "\"pid\":%d,\"tid\":0,\"ts\":%.3f}",
			         ev.event_type, cat, slot_pid, ts_us);
			break;
	}
}

}  /* namespace */

bool
YaapTraceWriteChromeJsonToFd(PipelineSharedControl *control,
                             dsa_area *dsa,
                             bool query_succeeded,
                             int fd,
                             YaapTraceExportSummary *summary_out)
{
	YaapTraceExportSummary summary{};
	if (summary_out != nullptr)
		*summary_out = summary;

	YaapTraceSharedHeader *shared = YaapTraceResolveSharedHeader(control, dsa);
	if (shared == nullptr || fd < 0)
		return false;

	/* Acquire all prior worker writes after OS worker-exit synchronization. */
	pg_read_barrier();

	const uint64_t export_begin_ns = YaapTraceNow();
	const uint64_t query_duration_ns = RelativeNs(export_begin_ns, shared->origin_ns);
	const YaapTraceLevel trace_mode = static_cast<YaapTraceLevel>(shared->trace_mode);

	const uint32_t num_pipelines = control->num_pipelines > 0
		? static_cast<uint32_t>(control->num_pipelines) : 0u;
	PgVector<PipelineProfileStats> pipeline_stats(num_pipelines);
	for (uint32_t p = 0; p < num_pipelines; ++p)
		pipeline_stats[p].pipeline_id = p;

	PgVector<ProcessProfileStats> proc_stats(shared->num_slots);

	uint64_t total_events = 0;
	uint64_t dropped_events = 0;
	uint32_t abnormal_processes = 0;
	PgVector<int32_t> abnormal_pids;
	bool cpu_time_available = false;

	for (uint32_t slot = 0; slot < shared->num_slots; ++slot)
	{
		YaapTraceBufferHeader *hdr = YaapTraceResolveBufferHeader(shared, dsa, slot);
		const uint64_t count = std::min<uint64_t>(
			YaapAtomicRead(&hdr->event_count), hdr->capacity);
		const uint64_t dropped = YaapAtomicRead(&hdr->dropped_count);
		total_events += count;
		dropped_events += dropped;
		if (hdr->cpu_clock_available != 0)
			cpu_time_available = true;

		ProcessProfileStats &ps = proc_stats[slot];
		ps.slot      = slot;
		ps.worker_id = hdr->worker_id;
		ps.os_pid    = DisplayPidForSlot(hdr, slot, shared->leader_pid);

		const auto st = static_cast<YaapTraceBufferState>(hdr->state);
		if (st == YaapTraceBufferState::ACTIVE || st == YaapTraceBufferState::ABORTED)
		{
			if (std::find(abnormal_pids.begin(), abnormal_pids.end(), ps.os_pid) == abnormal_pids.end())
			{
				abnormal_pids.push_back(ps.os_pid);
				++abnormal_processes;
			}
		}
		ps.active    = (slot == 0 || hdr->pid != 0 || count > 0);
		ps.rusage_user_ns            = hdr->rusage_user_ns;
		ps.rusage_sys_ns             = hdr->rusage_sys_ns;
		ps.voluntary_ctxt_switches   = hdr->voluntary_ctxt_switches;
		ps.involuntary_ctxt_switches = hdr->involuntary_ctxt_switches;
		ps.minor_page_faults         = hdr->minor_page_faults;
		ps.major_page_faults         = hdr->major_page_faults;

		if (count > 0)
		{
			const YaapTraceEvent *events = YaapTraceResolveBufferEvents(shared, dsa, slot);
			AttributeSlotTasksAndWaits(events, count, ps, pipeline_stats);
		}
	}

	uint64_t total_task_cpu_ns = 0;
	uint64_t total_top_level_emit_cpu_ns = 0;
	for (const auto &ps : proc_stats)
	{
		total_task_cpu_ns += ps.task_cpu_ns;
		total_top_level_emit_cpu_ns += ps.top_level_emit_cpu_ns;
	}

	uint64_t query_cpu_ns = total_task_cpu_ns + total_top_level_emit_cpu_ns;
	if (query_cpu_ns == 0 && !proc_stats.empty())
		query_cpu_ns = proc_stats[0].query_exec_cpu_ns;

	const bool complete = query_succeeded && dropped_events == 0 && abnormal_processes == 0;

	/* Detect whether leader_participates shares OS PID between Slot 0 and a Worker slot. */
	int32_t leader_display_pid = !proc_stats.empty() ? proc_stats[0].os_pid : shared->leader_pid;
	int32_t leader_shared_worker_id = LEADER_WORKER_INDEX;
	for (uint32_t slot = 1; slot < shared->num_slots; ++slot)
	{
		if (proc_stats[slot].active && proc_stats[slot].os_pid == leader_display_pid)
		{
			leader_shared_worker_id = proc_stats[slot].worker_id;
			break;
		}
	}

	BufferedFdWriter w(fd);
	w.Printf("{\"displayTimeUnit\":\"ms\",\"yaap_trace\":{"
	         "\"format_version\":%u,"
	         "\"trace_mode\":\"%s\","
	         "\"cpu_time_available\":%s,"
	         "\"execution_id\":%llu,"
	         "\"complete\":%s,"
	         "\"leader_pid\":%d,"
	         "\"worker_count\":%u,"
	         "\"query_duration_ns\":%llu,"
	         "\"query_cpu_ns\":%llu,"
	         "\"buffer_capacity_per_process\":%u,"
	         "\"total_events\":%llu,"
	         "\"dropped_events\":%llu,"
	         "\"abnormal_processes\":%u,"
	         "\"processes\":[",
	         shared->format_version,
	         TraceModeName(trace_mode),
	         cpu_time_available ? "true" : "false",
	         static_cast<unsigned long long>(shared->execution_id),
	         complete ? "true" : "false",
	         shared->leader_pid,
	         control->num_workers > 0
	             ? static_cast<uint32_t>(control->num_workers)
	             : (shared->num_slots > 0 ? (shared->num_slots - 1u) : 0u),
	         static_cast<unsigned long long>(query_duration_ns),
	         static_cast<unsigned long long>(query_cpu_ns),
	         shared->capacity_per_slot,
	         static_cast<unsigned long long>(total_events),
	         static_cast<unsigned long long>(dropped_events),
	         abnormal_processes);

	bool first_proc = true;
	for (const auto &ps : proc_stats)
	{
		if (!ps.active)
			continue;
		EmitCommaIfNeeded(w, first_proc);
		w.Printf("{\"slot\":%u,\"role\":\"%s\",\"worker_id\":%d,\"os_pid\":%d,"
		         "\"task_wall_ns\":%llu,\"task_cpu_ns\":%llu,\"idle_wall_ns\":%llu,"
		         "\"rusage\":{"
		         "\"user_ns\":%llu,\"sys_ns\":%llu,"
		         "\"voluntary_ctxt_switches\":%llu,\"involuntary_ctxt_switches\":%llu,"
		         "\"minor_page_faults\":%llu,\"major_page_faults\":%llu}}",
		         ps.slot,
		         ps.slot == 0 ? "leader" : "worker",
		         ps.worker_id,
		         ps.os_pid,
		         static_cast<unsigned long long>(ps.task_wall_ns),
		         static_cast<unsigned long long>(ps.task_cpu_ns),
		         static_cast<unsigned long long>(ps.idle_wall_ns),
		         static_cast<unsigned long long>(ps.rusage_user_ns),
		         static_cast<unsigned long long>(ps.rusage_sys_ns),
		         static_cast<unsigned long long>(ps.voluntary_ctxt_switches),
		         static_cast<unsigned long long>(ps.involuntary_ctxt_switches),
		         static_cast<unsigned long long>(ps.minor_page_faults),
		         static_cast<unsigned long long>(ps.major_page_faults));
	}

	w.WriteStr("],\"pipelines\":[");
	bool first_pipe = true;
	for (const auto &ps : pipeline_stats)
	{
		if (ps.pipeline_id >= num_pipelines && !ps.seen)
			continue;
		char desc[128];
		FormatPipelineDesc(control, dsa, ps.pipeline_id, desc, sizeof(desc));
		const double on_cpu_pct = ps.task_wall_ns > 0
			? (100.0 * static_cast<double>(ps.task_cpu_ns) / static_cast<double>(ps.task_wall_ns))
			: 0.0;
		EmitCommaIfNeeded(w, first_pipe);
		w.Printf("{\"pipeline_id\":%u,\"description\":\"%s\","
		         "\"task_count\":%llu,\"task_wall_ns\":%llu,\"task_cpu_ns\":%llu,"
		         "\"on_cpu_pct\":%.2f,\"compute_cpu_ns\":%llu,\"wait_cpu_ns\":%llu,"
		         "\"wait_off_cpu_by_kind_ns\":{",
		         ps.pipeline_id, desc,
		         static_cast<unsigned long long>(ps.task_count),
		         static_cast<unsigned long long>(ps.task_wall_ns),
		         static_cast<unsigned long long>(ps.task_cpu_ns),
		         on_cpu_pct,
		         static_cast<unsigned long long>(ps.compute_cpu_ns),
		         static_cast<unsigned long long>(ps.wait_cpu_ns));
		bool first_wk = true;
		for (size_t k = 1; k < kWaitKindCount; ++k)
		{
			if (ps.wait_off_cpu_by_kind_ns[k] == 0)
				continue;
			EmitCommaIfNeeded(w, first_wk);
			w.Printf("\"%s\":%llu",
			         WaitKindKeyName(static_cast<YaapTraceWaitKind>(k)),
			         static_cast<unsigned long long>(ps.wait_off_cpu_by_kind_ns[k]));
		}
		w.Printf("},\"unattributed_off_cpu_ns\":%llu}",
		         static_cast<unsigned long long>(ps.unattributed_off_cpu_ns));
	}

	w.WriteStr("]},\"traceEvents\":[");

	bool first_event = true;

	/* 1. Metadata events for Pipeline Scheduler virtual process and tracks. */
	EmitCommaIfNeeded(w, first_event);
	w.Printf("{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,"
	         "\"args\":{\"name\":\"YAAP Pipeline Scheduler\"}}",
	         kSchedulerTrackPid);
	EmitCommaIfNeeded(w, first_event);
	w.Printf("{\"name\":\"process_sort_index\",\"ph\":\"M\",\"pid\":%d,"
	         "\"args\":{\"sort_index\":0}}",
	         kSchedulerTrackPid);
	for (uint32_t p = 0; p < num_pipelines; ++p)
	{
		char desc[128];
		FormatPipelineDesc(control, dsa, p, desc, sizeof(desc));
		EmitCommaIfNeeded(w, first_event);
		w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%u,"
		         "\"args\":{\"name\":\"Pipeline %u: %s\"}}",
		         kSchedulerTrackPid, p, p, desc);
	}

	/* 2. Metadata events for Leader and every Worker process/tracks. */
	for (uint32_t slot = 0; slot < shared->num_slots; ++slot)
	{
		if (!proc_stats[slot].active)
			continue;

		const int32_t display_pid = proc_stats[slot].os_pid;
		if (slot == 0)
		{
			EmitCommaIfNeeded(w, first_event);
			if (leader_shared_worker_id != LEADER_WORKER_INDEX)
			{
				w.Printf("{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,"
				         "\"args\":{\"name\":\"YAAP Leader + Worker %d (pid %d)\"}}",
				         display_pid, leader_shared_worker_id, display_pid);
			}
			else
			{
				w.Printf("{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,"
				         "\"args\":{\"name\":\"YAAP Leader (pid %d)\"}}",
				         display_pid, display_pid);
			}
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"process_sort_index\",\"ph\":\"M\",\"pid\":%d,"
			         "\"args\":{\"sort_index\":1}}",
			         display_pid);
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%d,"
			         "\"args\":{\"name\":\"Leader Query\"}}",
			         display_pid, kLeaderQueryTid);
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":%d,"
			         "\"args\":{\"name\":\"Leader Wait\"}}",
			         display_pid, kLeaderWaitTid);
		}
		else
		{
			const int32_t wid = proc_stats[slot].worker_id;
			if (display_pid != leader_display_pid)
			{
				EmitCommaIfNeeded(w, first_event);
				w.Printf("{\"name\":\"process_name\",\"ph\":\"M\",\"pid\":%d,"
				         "\"args\":{\"name\":\"YAAP Worker %d (pid %d)\"}}",
				         display_pid, wid, display_pid);
				EmitCommaIfNeeded(w, first_event);
				w.Printf("{\"name\":\"process_sort_index\",\"ph\":\"M\",\"pid\":%d,"
				         "\"args\":{\"sort_index\":%u}}",
				         display_pid, slot + 1u);
			}
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":0,"
			         "\"args\":{\"name\":\"Execution\"}}",
			         display_pid);
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":1,"
			         "\"args\":{\"name\":\"Idle\"}}",
			         display_pid);
			EmitCommaIfNeeded(w, first_event);
			w.Printf("{\"name\":\"thread_name\",\"ph\":\"M\",\"pid\":%d,\"tid\":2,"
			         "\"args\":{\"name\":\"Scheduler\"}}",
			         display_pid);
		}
	}

	/* 3. Stream all recorded events directly from each process's DSA buffer. */
	for (uint32_t slot = 0; slot < shared->num_slots && w.Ok(); ++slot)
	{
		YaapTraceBufferHeader *hdr = YaapTraceResolveBufferHeader(shared, dsa, slot);
		const uint64_t count = std::min<uint64_t>(
			YaapAtomicRead(&hdr->event_count), hdr->capacity);
		if (count == 0)
			continue;

		const int32_t display_pid = proc_stats[slot].os_pid;
		const YaapTraceEvent *events = YaapTraceResolveBufferEvents(shared, dsa, slot);
		for (uint64_t i = 0; i < count && w.Ok(); ++i)
			EmitChromeEvent(w, first_event, events[i], slot, display_pid, hdr->worker_id);
	}

	w.WriteStr("]}\n");
	const bool flushed = w.Flush();
	const uint64_t export_end_ns = YaapTraceNow();

	summary.total_events       = total_events;
	summary.dropped_events     = dropped_events;
	summary.query_duration_ns  = query_duration_ns;
	summary.query_cpu_ns       = query_cpu_ns;
	summary.export_duration_ns = export_end_ns >= export_begin_ns
		? (export_end_ns - export_begin_ns) : 0u;
	summary.abnormal_processes = abnormal_processes;
	summary.trace_mode         = trace_mode;
	summary.cpu_time_available = cpu_time_available;
	summary.complete           = complete;
	summary.exported           = flushed;

	if (summary_out != nullptr)
		*summary_out = summary;
	if (!flushed && w.SavedErrno() != 0)
		errno = w.SavedErrno();
	return flushed;
}

YaapTraceExportSummary
YaapTraceCollectAndExport(PipelineSharedControl *control,
                          dsa_area *dsa,
                          bool query_succeeded)
{
	YaapTraceExportSummary summary{};

	/* Always detach leader before collecting so leader header state is finalized. */
	YaapTraceDetachProcess(!query_succeeded);

	YaapTraceSharedHeader *shared = YaapTraceResolveSharedHeader(control, dsa);
	if (shared == nullptr || shared->reported != 0)
		return summary;
	shared->reported = 1;

	/*
	 * If leader_participates aborted while attached to a Worker slot, Slot 0
	 * was still ACTIVE from before the slot switch. Finalize Slot 0 so it does
	 * not remain dangling ACTIVE.
	 */
	if (shared->num_slots > 0)
	{
		YaapTraceBufferHeader *slot0 = YaapTraceResolveBufferHeader(shared, dsa, 0);
		if (slot0 != nullptr &&
			static_cast<YaapTraceBufferState>(slot0->state) == YaapTraceBufferState::ACTIVE)
		{
			slot0->state = static_cast<uint32_t>(
				query_succeeded ? YaapTraceBufferState::FINALIZED : YaapTraceBufferState::ABORTED);
			pg_write_barrier();
		}
	}

	MemoryContext old_mcxt = CurrentMemoryContext;
	PG_TRY();
	{
		yaap::postgres::InvokeWithCppToPgBridge([&]() {
		if (pg_yaap::GetExecRuntimeConfig().trace_output_dir[0] == '\0')
		{
			elog(NOTICE,
			     "pg_yaap[trace] trace collected but not written: set pg_yaap.trace_output_dir to an absolute directory");
		}
		else if (!pg_yaap::GetExecRuntimeConfig().can_write_server_files)
		{
			elog(WARNING,
			     "pg_yaap[trace] trace file export requires superuser or pg_write_server_files");
		}
		else
		{
			char dir_clean[MAXPGPATH];
			strlcpy(dir_clean, pg_yaap::GetExecRuntimeConfig().trace_output_dir, sizeof(dir_clean));
			size_t dir_len = std::strlen(dir_clean);
			while (dir_len > 1 && dir_clean[dir_len - 1] == '/')
				dir_clean[--dir_len] = '\0';

			char path[MAXPGPATH + 128];
			const int path_len = std::snprintf(
				path, sizeof(path),
				"%s/yaap_trace_%d_%llu_%llu.json",
				dir_clean,
				shared->leader_pid,
				static_cast<unsigned long long>(shared->execution_id),
				static_cast<unsigned long long>(shared->origin_ns));
			if (path_len < 0 || static_cast<size_t>(path_len) >= MAXPGPATH)
			{
				elog(WARNING,
				     "pg_yaap[trace] trace file path exceeds MAXPGPATH (%d bytes)",
				     path_len);
				return;
			}

			int fd = OpenTransientFilePerm(path,
			                               O_WRONLY | O_CREAT | O_EXCL | PG_BINARY,
			                               S_IRUSR | S_IWUSR);
			if (fd < 0)
			{
				elog(WARNING, "pg_yaap[trace] could not create trace file \"%s\": %m", path);
			}
			else
			{
				struct ScopedTransientFd {
					int fd = -1;
					const char *unlink_path = nullptr;
					~ScopedTransientFd() noexcept
					{
						if (fd >= 0)
						{
							int f = fd;
							fd = -1;
							yaap::postgres::InvokePgCleanupNoThrow([f]() {
								(void) CloseTransientFile(f);
							});
							if (unlink_path != nullptr)
								(void) ::unlink(unlink_path);
						}
					}
				} fd_guard{fd, path};
				const bool write_ok = YaapTraceWriteChromeJsonToFd(
					control, dsa, query_succeeded, fd, &summary);
				int saved_errno = errno;
				fd_guard.fd = -1;
				int close_rc = CloseTransientFile(fd);
				if (!write_ok || close_rc != 0)
				{
					::unlink(path);
					errno = saved_errno;
					summary.exported = false;
					elog(WARNING, "pg_yaap[trace] failed to write trace file \"%s\": %m", path);
				}
				else
				{
					if (summary.dropped_events > 0)
					{
						elog(WARNING,
						     "pg_yaap[trace] buffer full: dropped %llu events",
						     static_cast<unsigned long long>(summary.dropped_events));
					}
					elog(NOTICE,
					     "pg_yaap[trace] file=%s mode=%s status=%s events=%llu dropped=%llu query_ms=%.3f cpu_ms=%.3f export_ms=%.3f",
					     path,
					     TraceModeName(summary.trace_mode),
					     summary.complete ? "complete" : "partial",
					     static_cast<unsigned long long>(summary.total_events),
					     static_cast<unsigned long long>(summary.dropped_events),
					     static_cast<double>(summary.query_duration_ns) / 1e6,
					     static_cast<double>(summary.query_cpu_ns) / 1e6,
					     static_cast<double>(summary.export_duration_ns) / 1e6);
				}
			}
		}
		});
	}
	PG_CATCH();
	{
		MemoryContextSwitchTo(old_mcxt);
		FlushErrorState();
		elog(WARNING, "pg_yaap[trace] trace export aborted due to internal error");
	}
	PG_END_TRY();

	return summary;
}

}  /* namespace pipeline */
}  /* namespace pg_yaap */
