/* Exercise the production TaskScheduler + DsmTaskQueue explicit Event DAG &
 * DuckDB-style MetaPipeline protocol with real PG atomics across forked
 * processes in shared memory. */
extern "C" {
#include "postgres.h"
#include "storage/proc.h"
#include "storage/procarray.h"
#include "utils/dsa.h"
#include "utils/memutils.h"
}

#include <algorithm>
#include <atomic>
#include <cassert>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#include "compiler/pipeline_graph_builder.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/shared_channel_state.hpp"
#include "runtime/task_scheduler.hpp"

/* ---- Minimal PostgreSQL backend stubs ---- */

sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;
volatile uint32 InterruptHoldoffCount = 0;
volatile uint32 QueryCancelHoldoffCount = 0;

static PGPROC g_procs[8];
static pg_atomic_uint32 *g_leader_wakes = nullptr;
static pg_atomic_uint32 *g_worker_wakes = nullptr;
static pg_atomic_uint32 *g_proc_latches = nullptr;
static char g_last_error[256];

struct FakeDsaHeader {
    pg_atomic_uint64 offset;
    size_t capacity;
};

static char *g_dsa_base = nullptr;

extern "C" {

void *MemoryContextAlloc(MemoryContext, Size size) { return std::malloc(size ? size : 1); }
void *MemoryContextAllocZero(MemoryContext, Size size) { return std::calloc(1, size ? size : 1); }
void *MemoryContextAllocExtended(MemoryContext, Size size, int flags) {
    if (flags & MCXT_ALLOC_ZERO)
        return std::calloc(1, size ? size : 1);
    return std::malloc(size ? size : 1);
}
void *MemoryContextAllocAligned(MemoryContext, Size size, Size alignto, int flags) {
    const size_t align = alignto < sizeof(void *) ? sizeof(void *) : alignto;
    const size_t rounded = ((size ? size : 1) + align - 1) & ~(align - 1);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, align, rounded) != 0)
        std::abort();
    if (flags & MCXT_ALLOC_ZERO)
        std::memset(ptr, 0, rounded);
    return ptr;
}
void *palloc(Size size) { return std::malloc(size ? size : 1); }
char *pstrdup(const char *in) {
    const size_t n = std::strlen(in) + 1;
    char *out = static_cast<char *>(palloc(n));
    std::memcpy(out, in, n);
    return out;
}
void pfree(void *ptr) { std::free(ptr); }
MemoryContext AllocSetContextCreateInternal(MemoryContext, const char *, Size, Size, Size) { return nullptr; }
#if PG_VERSION_NUM >= 160000
MemoryContext GetMemoryChunkContext(void *) { return nullptr; }
#endif
void MemoryContextSetParent(MemoryContext, MemoryContext) {}
void MemoryContextDelete(MemoryContext) {}
ErrorData *CopyErrorData(void) { return nullptr; }
int geterrcode(void) { return ERRCODE_INTERNAL_ERROR; }
void FlushErrorState(void) {}
void FreeErrorData(ErrorData *edata) { std::free(edata); }
void ReThrowError(ErrorData *) {
    if (PG_exception_stack != nullptr)
        siglongjmp(*PG_exception_stack, 1);
    std::abort();
}
bool errstart(int elevel, const char *) {
    g_last_error[0] = '\0';
    return elevel >= ERROR;
}
int errcode(int) { return 0; }
int errmsg(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    ::vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
    return 0;
}
int errdetail(const char *, ...) { return 0; }
int errhint(const char *, ...) { return 0; }

dsa_pointer dsa_allocate_extended(dsa_area *, size_t size, int flags) {
    assert(g_dsa_base != nullptr);
    auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
    const size_t aligned = MAXALIGN(size ? size : 8);
    const uint64_t off = pg_atomic_fetch_add_u64(&hdr->offset, aligned);
    assert(off + aligned <= hdr->capacity);
    if (flags & DSA_ALLOC_ZERO)
        std::memset(g_dsa_base + off, 0, aligned);
    return static_cast<dsa_pointer>(off);
}

void *dsa_get_address(dsa_area *, dsa_pointer dp) {
    if (!DsaPointerIsValid(dp))
        return nullptr;
    return g_dsa_base + dp;
}

void dsa_trim(dsa_area *) {}

PGPROC *BackendPidGetProc(int pid) {
    if (pid == 100)
        return &g_procs[0];
    if (pid >= 101 && pid <= 107)
        return &g_procs[pid - 100];
    return nullptr;
}

void SetLatch(Latch *latch) {
    if (g_proc_latches != nullptr) {
        for (int i = 0; i < 8; ++i) {
            if (latch == &g_procs[i].procLatch) {
                pg_atomic_write_membarrier_u32(&g_proc_latches[i], 1);
                break;
            }
        }
    }
    if (latch == &g_procs[0].procLatch && g_leader_wakes != nullptr)
        pg_atomic_fetch_add_u32(g_leader_wakes, 1);
    else if (g_worker_wakes != nullptr)
        pg_atomic_fetch_add_u32(g_worker_wakes, 1);
}

#undef fprintf
#undef snprintf
#undef vfprintf
#undef vsnprintf

#if PG_VERSION_NUM >= 160000
void ExceptionalCondition(const char *cond, const char *file, int line) {
#else
void ExceptionalCondition(const char *cond, const char *errorType, const char *file, int line) {
    (void) errorType;
#endif
    ::fprintf(stderr, "ASSERT FAILED: %s at %s:%d\n", cond, file, line);
    std::abort();
}

int pg_vsnprintf(char *str, size_t count, const char *fmt, va_list args) {
    return ::vsnprintf(str, count, fmt, args);
}

int pg_snprintf(char *str, size_t count, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = ::vsnprintf(str, count, fmt, ap);
    va_end(ap);
    return r;
}

int pg_fprintf(FILE *stream, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = ::vfprintf(stream, fmt, ap);
    va_end(ap);
    return r;
}

void pg_re_throw(void) {
    if (PG_exception_stack != nullptr)
        siglongjmp(*PG_exception_stack, 1);
    std::abort();
}

bool errstart_cold(int elevel, const char *) {
    g_last_error[0] = '\0';
    return elevel >= ERROR;
}

int errmsg_internal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    ::vsnprintf(g_last_error, sizeof(g_last_error), fmt, ap);
    va_end(ap);
    return 0;
}

void errfinish(const char *, int, const char *) {
    if (PG_exception_stack != nullptr)
        siglongjmp(*PG_exception_stack, 1);
    ::fprintf(stderr, "UNCAUGHT PG ERROR: %s\n", g_last_error);
    std::abort();
}

} /* extern "C" */

namespace pg_yaap::buffer {

bool YaapBufferOverSoftLimit(const YaapBufferSharedState *state)
{
    if (state == nullptr || state->soft_limit == 0)
        return false;
    return pg_atomic_read_u64(const_cast<pg_atomic_uint64 *>(&state->resident_bytes)) >=
        state->soft_limit;
}

} /* namespace pg_yaap::buffer */

namespace pg_yaap::pipeline {

YaapTraceLocalState *g_yaap_trace_local = nullptr;
YaapTraceLocalState *g_yaap_trace_detail_local = nullptr;
void YaapTraceRecordInstantImpl(YaapTraceEventType, YaapTraceCategory, uint32_t, uint32_t, uint64_t) noexcept {}

} /* namespace pg_yaap::pipeline */

using namespace pg_yaap::pipeline;

namespace {

struct SharedMockState {
    pg_atomic_uint32 leader_wakes;
    pg_atomic_uint32 worker_wakes;
    pg_atomic_uint32 proc_latches[8];
    pg_atomic_uint32 run_done[64];
    pg_atomic_uint32 combine_done[64];
    pg_atomic_uint32 finalize_done[64];
    pg_atomic_uint32 op_work_done[64];
    pg_atomic_uint32 task_seen[64 * 32];
    pg_atomic_uint32 total_tasks_executed;
};

struct MockGlobalSource : GlobalSourceState {};
struct MockGlobalSink : GlobalSinkState {};

class MockSourceOp final : public ExecOperator {
public:
    MockSourceOp(int max_threads, bool parallel)
        : ExecOperator(ExecOperatorType::SEQ_SCAN),
          max_threads_(max_threads), parallel_(parallel) {}

    bool IsSource() const override { return true; }
    bool ParallelSource() const override { return parallel_; }
    int MaxThreads(ExecCtx &) const override { return max_threads_; }
    std::unique_ptr<GlobalSourceState> GetGlobalSourceState(ExecCtx &) override {
        return std::make_unique<MockGlobalSource>();
    }

private:
    int max_threads_;
    bool parallel_;
};

class MockSinkOp final : public ExecOperator {
public:
    MockSinkOp(int max_threads, SinkTaskPlan combine_plan, SinkTaskPlan finalize_plan,
               bool combine_trivial = false)
        : ExecOperator(ExecOperatorType::OUTPUT),
          max_threads_(max_threads),
          combine_plan_(combine_plan),
          finalize_plan_(finalize_plan),
          combine_trivial_(combine_trivial) {}

    bool IsSink() const override { return true; }
    int MaxThreads(ExecCtx &) const override { return max_threads_; }
    bool CombineIsTrivial() const override { return combine_trivial_; }
    SinkTaskPlan GetCombineTaskPlan(ExecCtx &, uint32_t) const override { return combine_plan_; }
    SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &, uint32_t) const override { return finalize_plan_; }
    std::unique_ptr<GlobalSinkState> GetGlobalSinkState(ExecCtx &) override {
        return std::make_unique<MockGlobalSink>();
    }

private:
    int max_threads_;
    SinkTaskPlan combine_plan_;
    SinkTaskPlan finalize_plan_;
    bool combine_trivial_;
};

struct TestArena {
    void *mem = nullptr;
    size_t total_bytes = 0;
    PipelineSharedControl *control = nullptr;
    DsmTaskQueue *queue = nullptr;
    SharedMockState *mock = nullptr;

    TestArena(uint32_t queue_cap, int num_workers, size_t dsa_bytes = 2 * 1024 * 1024) {
        const size_t qbytes = DsmTaskQueue::EstimateSize(queue_cap, static_cast<uint32_t>(num_workers));
        total_bytes = MAXALIGN(sizeof(PipelineSharedControl)) +
                      MAXALIGN(qbytes) +
                      MAXALIGN(sizeof(SharedMockState)) +
                      dsa_bytes;
        mem = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
        assert(mem != MAP_FAILED);
        char *ptr = static_cast<char *>(mem);
        control = new (ptr) PipelineSharedControl();
        ptr += MAXALIGN(sizeof(PipelineSharedControl));
        queue = DsmTaskQueue::InitInPlace(ptr, queue_cap, static_cast<uint32_t>(num_workers));
        ptr += MAXALIGN(qbytes);
        mock = reinterpret_cast<SharedMockState *>(ptr);
        std::memset(mock, 0, sizeof(SharedMockState));
        ptr += MAXALIGN(sizeof(SharedMockState));
        g_dsa_base = ptr;
        auto *hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
        pg_atomic_init_u64(&hdr->offset, MAXALIGN(sizeof(FakeDsaHeader)));
        hdr->capacity = dsa_bytes;

        g_leader_wakes = &mock->leader_wakes;
        g_worker_wakes = &mock->worker_wakes;
        g_proc_latches = mock->proc_latches;
        for (int i = 0; i < 8; ++i)
            g_procs[i].pid = (i == 0) ? 100 : (100 + i);
        control->leader_pid = 100;
        control->num_workers = num_workers;
        pg_atomic_init_u32(&control->shutdown_requested, 0);
        pid_t pids[7] = {101, 102, 103, 104, 105, 106, 107};
        queue->RegisterWorkerPids(pids, static_cast<uint32_t>(num_workers));
    }

    ~TestArena() {
        g_dsa_base = nullptr;
        g_leader_wakes = nullptr;
        g_worker_wakes = nullptr;
        g_proc_latches = nullptr;
        munmap(mem, total_bytes);
    }
};

using DependencyMap = std::unordered_map<PipelineId, std::vector<PipelineId>>;

/* Build an explicit FrozenCompiledPlan with MetaPipelines (auto-coalescing
 * pipelines that share the same sink pointer) and explicit EventSpecs, plus
 * optional sink OPERATOR_WORK post-finalize events (for e.g. Build Prep). */
static yaap::core::FrozenCompiledPlan BuildCompiledPlan(
    const std::vector<std::unique_ptr<Pipeline>> &pipelines,
    const DependencyMap &deps = {},
    const std::unordered_map<PipelineId, bool> &post_finalize_op_work = {}) {
    yaap::core::CompiledPlanArenaBuilder arena;
    (void) arena.ReserveHeader<CompiledPlanHeader>();
    const size_t n_pipes = pipelines.size();
    const auto pipes_slice = arena.AllocateSlice<PipelineSpec>(n_pipes);
    uint32_t total_stages = 0;
    for (const auto &p : pipelines)
        total_stages += static_cast<uint32_t>(2 + p->ops.size());
    const auto stages_slice = arena.AllocateSlice<OpDescriptor>(total_stages);

    std::unordered_map<const ExecOperator *, OperatorId> op_ids;
    auto get_oid = [&](const ExecOperator *op) -> OperatorId {
        return op_ids.emplace(op, static_cast<OperatorId>(op_ids.size())).first->second;
    };

    /* Group pipelines sharing the same sink operator pointer into one MetaPipeline. */
    std::vector<std::vector<uint32_t>> meta_members;
    std::unordered_map<const ExecOperator *, uint32_t> sink_to_meta;
    std::vector<uint32_t> pipe_to_meta(n_pipes, 0);
    for (size_t i = 0; i < n_pipes; ++i) {
        const auto *sk = pipelines[i]->sink;
        auto it = sink_to_meta.find(sk);
        uint32_t mid = 0;
        if (it == sink_to_meta.end()) {
            mid = static_cast<uint32_t>(meta_members.size());
            sink_to_meta.emplace(sk, mid);
            meta_members.emplace_back();
        } else {
            mid = it->second;
        }
        pipe_to_meta[i] = mid;
        pipelines[i]->meta_pipeline_id = mid;
        meta_members[mid].push_back(static_cast<uint32_t>(i));
    }

    const size_t n_metas = meta_members.size();
    const auto metas_slice = arena.AllocateSlice<MetaPipelineSpec>(n_metas);

    StageId next_sid = 0;
    for (size_t i = 0; i < n_pipes; ++i) {
        const auto &p = pipelines[i];
        const uint32_t stage_offset = next_sid;
        auto emit = [&](const ExecOperator *op) {
            OpDescriptor d{};
            d.operator_id = get_oid(op);
            d.stage_id = next_sid;
            d.shared_channel_id = kInvalidRuntimeId;
            d.secondary_channel_id = kInvalidRuntimeId;
            arena.MutableSlicePtr(stages_slice)[next_sid++] = d;
        };
        emit(p->source);
        for (const ExecOperator *mid : p->ops) emit(mid);
        emit(p->sink);
        std::vector<uint32_t> dep_ids;
        if (auto it = deps.find(p->id); it != deps.end()) {
            for (PipelineId d : it->second) dep_ids.push_back(static_cast<uint32_t>(d));
        }
        const auto deps_slice = arena.AppendSlice(dep_ids.data(), dep_ids.size());
        PipelineSpec ps{};
        ps.pipeline_id = p->id;
        ps.stage_offset = stage_offset;
        ps.stage_count = next_sid - stage_offset;
        ps.meta_pipeline_id = pipe_to_meta[i];
        ps.depends_on = deps_slice;
        ps.max_workers = p->max_workers;
        if (p->exclusive_run)
            ps.flags |= kPipelineFlagExclusiveRun;
        arena.MutableSlicePtr(pipes_slice)[i] = ps;
    }

    struct DraftEv {
        EventSpec spec{};
        std::vector<uint32_t> succs;
    };
    std::vector<DraftEv> events;
    auto add_ev = [&](EventAction action, int32_t pid, uint32_t mid,
                      StageId sid, OperatorId oid, EventStageRole role) -> uint32_t {
        const uint32_t eid = static_cast<uint32_t>(events.size());
        DraftEv ev{};
        ev.spec.event_id = eid;
        ev.spec.pipeline_id = pid;
        ev.spec.meta_pipeline_id = mid;
        ev.spec.target_stage_id = sid;
        ev.spec.operator_id = oid;
        ev.spec.action = action;
        ev.spec.stage_role = role;
        ev.spec.stage_op_idx = 0;
        events.push_back(std::move(ev));
        return eid;
    };

    std::vector<uint32_t> pipe_run_ev(n_pipes, UINT32_MAX);
    std::vector<uint32_t> meta_done_ev(n_metas, UINT32_MAX);
    std::vector<std::pair<uint32_t, uint32_t>> edges;

    const auto *pspecs = arena.MutableSlicePtr(pipes_slice);
    const auto *stspecs = arena.MutableSlicePtr(stages_slice);
    for (size_t m = 0; m < n_metas; ++m) {
        const auto &members = meta_members[m];
        for (uint32_t fpid : members) {
            const auto &ps = pspecs[fpid];
            const auto &src_st = stspecs[ps.stage_offset];
            pipe_run_ev[fpid] = add_ev(EventAction::PIPELINE_RUN, static_cast<int32_t>(fpid),
                                       static_cast<uint32_t>(m), src_st.stage_id,
                                       src_st.operator_id, EventStageRole::SOURCE);
        }
        const uint32_t sink_fpid = members.back();
        const auto &sink_ps = pspecs[sink_fpid];
        const auto &sink_st = stspecs[sink_ps.stage_offset + sink_ps.stage_count - 1];
        const uint32_t comb_ev = add_ev(EventAction::SINK_COMBINE, static_cast<int32_t>(sink_fpid),
                                        static_cast<uint32_t>(m), sink_st.stage_id,
                                        sink_st.operator_id, EventStageRole::SINK);
        const uint32_t fin_ev = add_ev(EventAction::SINK_FINALIZE, static_cast<int32_t>(sink_fpid),
                                       static_cast<uint32_t>(m), sink_st.stage_id,
                                       sink_st.operator_id, EventStageRole::SINK);
        for (uint32_t fpid : members)
            edges.emplace_back(pipe_run_ev[fpid], comb_ev);
        edges.emplace_back(comb_ev, fin_ev);

        uint32_t done_ev = fin_ev;
        auto ow_it = post_finalize_op_work.find(static_cast<PipelineId>(sink_fpid));
        if (ow_it != post_finalize_op_work.end() && ow_it->second) {
            const uint32_t prep_ev = add_ev(EventAction::OPERATOR_WORK, static_cast<int32_t>(sink_fpid),
                                            static_cast<uint32_t>(m), sink_st.stage_id,
                                            sink_st.operator_id, EventStageRole::SINK);
            edges.emplace_back(fin_ev, prep_ev);
            done_ev = prep_ev;
        }
        meta_done_ev[m] = done_ev;

        MetaPipelineSpec ms{};
        ms.meta_pipeline_id = static_cast<uint32_t>(m);
        ms.sink_pipeline_id = static_cast<int32_t>(sink_fpid);
        ms.sink_channel_id = kInvalidRuntimeId;
        ms.sink_operator_id = sink_st.operator_id;
        ms.completion_event_id = done_ev;
        ms.pipelines = arena.AppendSlice(members.data(), members.size());
        arena.MutableSlicePtr(metas_slice)[m] = ms;
    }

    for (size_t i = 0; i < n_pipes; ++i) {
        auto it = deps.find(pipelines[i]->id);
        if (it == deps.end())
            continue;
        for (PipelineId dep_pid : it->second) {
            const uint32_t dep_idx = static_cast<uint32_t>(dep_pid);
            assert(dep_idx < n_pipes);
            if (pipe_to_meta[dep_idx] == pipe_to_meta[i])
                edges.emplace_back(pipe_run_ev[dep_idx], pipe_run_ev[i]);
            else
                edges.emplace_back(meta_done_ev[pipe_to_meta[dep_idx]], pipe_run_ev[i]);
        }
    }

    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    for (const auto &[u, v] : edges) {
        events[u].succs.push_back(v);
        events[v].spec.initial_deps += 1;
    }

    const auto events_slice = arena.AllocateSlice<EventSpec>(events.size());
    for (size_t e = 0; e < events.size(); ++e) {
        events[e].spec.successors = arena.AppendSlice(events[e].succs.data(), events[e].succs.size());
        arena.MutableSlicePtr(events_slice)[e] = events[e].spec;
    }

    const uint32_t total_bytes = static_cast<uint32_t>(
        yaap::core::AlignedByteBuffer::AlignUp(arena.CurrentBytes(), yaap::core::kCompiledPlanAlignment));
    auto *hdr = arena.MutableHeader<CompiledPlanHeader>();
    hdr->magic = yaap::core::kCompiledPlanMagic;
    hdr->binary_abi_tag = kCompiledPlanBinaryAbiTag;
    hdr->total_bytes = total_bytes;
    hdr->max_alignment = static_cast<uint32_t>(yaap::core::kCompiledPlanAlignment);
    hdr->num_pipelines = static_cast<uint32_t>(n_pipes);
    hdr->num_meta_pipelines = static_cast<uint32_t>(n_metas);
    hdr->num_events = static_cast<uint32_t>(events.size());
    hdr->num_operators = static_cast<uint32_t>(op_ids.size());
    hdr->num_stages = total_stages;
    hdr->num_shared_channels = 0;
    hdr->num_runtime_filters = 0;
    hdr->_hdr_pad0 = 0;
    hdr->pipelines = pipes_slice;
    hdr->meta_pipelines = metas_slice;
    hdr->events = events_slice;
    hdr->stages = stages_slice;
    hdr->channels = {};
    hdr->runtime_filters = {};
    return arena.Freeze();
}

static bool ExpectRawBuildError(
    const yaap::core::FrozenCompiledPlan &plan,
    ExecCtx &ctx,
    const char *needle) {
    bool caught = false;
    PG_TRY();
    {
        TaskScheduler::BuildEvents(plan.data(), plan.size(), ctx);
    }
    PG_CATCH();
    {
        caught = true;
    }
    PG_END_TRY();
    return caught && std::strstr(g_last_error, needle) != nullptr;
}

static void WaitChildOk(pid_t child) {
    int status = 0;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void TestValidationErrors() {
    TestArena arena(4, 2);
    ExecCtx ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};

    MockSourceOp src(2, true);
    MockSinkOp sink0(2, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink1(2, {0, 0, false}, {1, 1, false}, true);

    /* 1. Cycle detection (0 -> 1 -> 0). */
    {
        std::vector<std::unique_ptr<Pipeline>> pipes;
        auto p0 = std::make_unique<Pipeline>();
        p0->id = 0; p0->source = &src; p0->sink = &sink0;
        auto p1 = std::make_unique<Pipeline>();
        p1->id = 1; p1->source = &src; p1->sink = &sink1;
        pipes.push_back(std::move(p0));
        pipes.push_back(std::move(p1));
        auto plan = BuildCompiledPlan(pipes, {{0, {1}}, {1, {0}}});
        assert(ExpectRawBuildError(plan, ctx, "cycle"));
    }

    /* 2. Out-of-range event successor. */
    {
        std::vector<std::unique_ptr<Pipeline>> pipes;
        auto p0 = std::make_unique<Pipeline>();
        p0->id = 0; p0->source = &src; p0->sink = &sink0;
        pipes.push_back(std::move(p0));
        auto valid_plan = BuildCompiledPlan(pipes);
        yaap::core::AlignedByteBuffer mutated;
        mutated.ResizeZero(valid_plan.size());
        std::memcpy(mutated.data(), valid_plan.data(), valid_plan.size());
        auto *hdr = reinterpret_cast<CompiledPlanHeader *>(mutated.data());
        auto *evs = reinterpret_cast<EventSpec *>(mutated.data() + hdr->events.byte_offset);
        uint32_t *succ0 = reinterpret_cast<uint32_t *>(mutated.data() + evs[0].successors.byte_offset);
        succ0[0] = 999u;
        bool caught = false;
        PG_TRY();
        {
            TaskScheduler::BuildEvents(mutated.data(), static_cast<uint32_t>(mutated.size()), ctx);
        }
        PG_CATCH();
        {
            caught = true;
        }
        PG_END_TRY();
        assert(caught && std::strstr(g_last_error, "out of range") != nullptr);
    }
}

static void TestDeepZeroTaskChain() {
    constexpr uint32_t kDepth = 20;
    TestArena arena(4, 1);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    std::vector<std::unique_ptr<MockSourceOp>> srcs;
    std::vector<std::unique_ptr<MockSinkOp>> sinks;
    DependencyMap deps;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (uint32_t i = 0; i < kDepth; ++i) {
        srcs.push_back(std::make_unique<MockSourceOp>(1, false));
        sinks.push_back(std::make_unique<MockSinkOp>(1, SinkTaskPlan{0, 0, false}, SinkTaskPlan{0, 0, false}, true));
        auto p = std::make_unique<Pipeline>();
        p->id = i;
        p->source = srcs.back().get();
        p->sink = sinks.back().get();
        if (i > 0) {
            const PipelineId prev = static_cast<PipelineId>(i - 1);
            deps[static_cast<PipelineId>(i)] = {prev, prev};
        }
        lookup.Register(i, p.get());
        pipes.push_back(std::move(p));
    }
    auto plan = BuildCompiledPlan(pipes, deps);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    assert(events[3].dependencies_remaining == 1);

    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));
    ExecCtx worker_ctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler scheduler(worker_ctx, *arena.queue, lookup);

    uint32_t completed_runs = 0;
    while (pg_atomic_read_membarrier_u32(&arena.control->events_remaining) > 0) {
        scheduler.Advance();
        TaskDescriptor desc{};
        if (arena.queue->TryPop(&desc)) {
            assert(static_cast<EventAction>(desc.action) == EventAction::PIPELINE_RUN);
            assert(desc.pipeline_id == completed_runs);
            ++completed_runs;
            scheduler.CompleteTask(desc.event_id);
        }
    }
    assert(completed_runs == kDepth);
    assert(pg_atomic_read_u32(&arena.mock->leader_wakes) == 1);
}

static void TestDiamondAndSmallQueueMultiprocess() {
    constexpr int kWorkers = 4;
    TestArena arena(2 /* tiny queue capacity < task batch! */, kWorkers);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};

    std::vector<std::unique_ptr<Pipeline>> pipes;
    DependencyMap deps;
    MockSourceOp src(kWorkers, true);
    MockSinkOp sink0(kWorkers, {8, 4, true}, {4, 4, true}, false);
    MockSinkOp sink1(kWorkers, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink2(kWorkers, {4, 4, true}, {1, 1, false}, false);
    MockSinkOp sink3(kWorkers, {0, 0, false}, {1, 1, false}, true);

    auto make_pipe = [&](PipelineId id, MockSinkOp &sink, std::initializer_list<PipelineId> dlist) {
        auto p = std::make_unique<Pipeline>();
        p->id = id;
        p->source = &src;
        p->sink = &sink;
        if (dlist.size() > 0) deps[id].assign(dlist.begin(), dlist.end());
        return p;
    };
    pipes.push_back(make_pipe(0, sink0, {}));
    pipes.push_back(make_pipe(1, sink1, {0}));
    pipes.push_back(make_pipe(2, sink2, {0}));
    pipes.push_back(make_pipe(3, sink3, {1, 2}));

    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (auto &p : pipes)
        lookup.Register(p->id, p.get());

    /* Mark every MetaPipeline as having used 4 slots so non-trivial combine runs. */
    auto plan = BuildCompiledPlan(pipes, deps);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    auto *metas = static_cast<MetaPipelineShmState *>(
        dsa_get_address(nullptr, arena.control->meta_pipeline_states_root));
    for (uint32_t m = 0; m < arena.control->meta_pipeline_count; ++m)
        pg_atomic_write_u32(&metas[m].used_slot_count, kWorkers);

    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    pid_t kids[kWorkers];
    for (int w = 0; w < kWorkers; ++w) {
        kids[w] = fork();
        assert(kids[w] >= 0);
        if (kids[w] == 0) {
            ExecCtx wctx{nullptr, nullptr, w, arena.control};
            TaskScheduler sched(wctx, *arena.queue, lookup);
            while (pg_atomic_read_membarrier_u32(&arena.control->events_remaining) > 0) {
                const bool adv = sched.Advance();
                TaskDescriptor desc{};
                if (!arena.queue->TryPop(&desc)) {
                    if (adv || sched.Advance())
                        continue;
                    sched_yield();
                    continue;
                }
                const uint32_t pid = desc.pipeline_id;
                const uint32_t slot = desc.event_id * 32 + desc.task_index;
                assert(slot < 64 * 32);
                uint32_t exp = 0;
                assert(pg_atomic_compare_exchange_u32(&arena.mock->task_seen[slot], &exp, 1));

                const auto act = static_cast<EventAction>(desc.action);
                if (act == EventAction::PIPELINE_RUN) {
                    if (pid == 1 || pid == 2)
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[0]) == 4);
                    if (pid == 3) {
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[1]) == 1);
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[2]) == 1);
                    }
                    pg_atomic_fetch_add_u32(&arena.mock->run_done[pid], 1);
                } else if (act == EventAction::SINK_COMBINE) {
                    assert(pg_atomic_read_membarrier_u32(&arena.mock->run_done[pid]) == kWorkers);
                    pg_atomic_fetch_add_u32(&arena.mock->combine_done[pid], 1);
                } else if (act == EventAction::SINK_FINALIZE) {
                    assert(pg_atomic_read_membarrier_u32(&arena.mock->run_done[pid]) == kWorkers);
                    if (pid == 0)
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->combine_done[0]) == 8);
                    if (pid == 2)
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->combine_done[2]) == 4);
                    pg_atomic_fetch_add_u32(&arena.mock->finalize_done[pid], 1);
                }
                pg_atomic_fetch_add_u32(&arena.mock->total_tasks_executed, 1);
                sched.CompleteTask(desc.event_id);
            }
            _exit(0);
        }
    }
    for (pid_t kid : kids)
        WaitChildOk(kid);

    assert(pg_atomic_read_u32(&arena.mock->total_tasks_executed) == 35);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
    assert(pg_atomic_read_u32(&arena.mock->leader_wakes) == 1);

    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    for (EventId id = 0; id < arena.control->event_count; ++id) {
        assert(events[id].phase == SharedEventPhase::FINISHED);
        assert(events[id].activated_by >= 0 && events[id].completed_by >= 0);
    }
}

static void TestAbortBlocksSuccessorRelease() {
    TestArena arena(4, 2);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    MockSourceOp src(1, false);
    MockSinkOp sink0(1, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink1(1, {0, 0, false}, {1, 1, false}, true);
    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0; p0->source = &src; p0->sink = &sink0;
    auto p1 = std::make_unique<Pipeline>();
    p1->id = 1; p1->source = &src; p1->sink = &sink1;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    lookup.Register(1, p1.get());
    pipes.push_back(std::move(p0));
    pipes.push_back(std::move(p1));

    auto plan = BuildCompiledPlan(pipes, {{1, {0}}});
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());
    TaskDescriptor desc{};
    assert(arena.queue->TryPop(&desc) && desc.pipeline_id == 0);

    pg_atomic_write_u32(&arena.control->shutdown_requested, 1);
    assert(!sched.Advance());
    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    assert(events[3].phase == SharedEventPhase::WAITING);
    assert(events[3].dependencies_remaining == 1);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 6);
}

static void TestDispatchPriorityFinalizeCombineOpWorkRun() {
    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    MockSourceOp src_p0(1, false);
    MockSourceOp src_p1(1, false);
    MockSourceOp src_p2(2, true);
    MockSourceOp src_p3(1, false);
    MockSinkOp sink_p0(1, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink_p1(1, {1, 1, true}, {1, 1, false}, false);
    MockSinkOp sink_p2(2, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink_p3(1, {0, 0, false}, {1, 1, false}, true);
    auto make_pipe = [](PipelineId id, MockSourceOp &src, MockSinkOp &sink) {
        auto p = std::make_unique<Pipeline>();
        p->id = id; p->source = &src; p->sink = &sink;
        return p;
    };
    pipes.push_back(make_pipe(0, src_p0, sink_p0));
    pipes.push_back(make_pipe(1, src_p1, sink_p1));
    pipes.push_back(make_pipe(2, src_p2, sink_p2));
    pipes.push_back(make_pipe(3, src_p3, sink_p3));
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (auto &p : pipes)
        lookup.Register(p->id, p.get());

    auto plan = BuildCompiledPlan(pipes, {}, {{1, true}});
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    assert(arena.control->event_count == 13); /* 4*3 + 1 OPERATOR_WORK != 3*N! */
    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    for (EventId id = 0; id < arena.control->event_count; ++id) {
        events[id].phase = SharedEventPhase::FINISHED;
        events[id].dependencies_remaining = 0;
        events[id].task_count = 0;
        events[id].next_task = 0;
        pg_atomic_write_u32(&events[id].tasks_remaining, 0);
        pg_atomic_write_u32(&events[id].tasks_in_flight, 0);
    }
    auto arm = [&](EventId id, EventAction act) {
        events[id].phase = SharedEventPhase::RUNNING;
        events[id].current_dispatch_action = static_cast<uint8_t>(act);
        events[id].task_count = 1;
        events[id].max_concurrency = 1;
        events[id].next_task = 0;
        pg_atomic_write_u32(&events[id].tasks_remaining, 1);
    };
    arm(0, EventAction::PIPELINE_RUN);      /* P0 RUN */
    arm(6, EventAction::OPERATOR_WORK);     /* P1 BuildPrep OPERATOR_WORK */
    arm(8, EventAction::SINK_COMBINE);      /* P2 COMBINE */
    arm(12, EventAction::SINK_FINALIZE);    /* P3 FINALIZE */

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());

    TaskDescriptor d0{}, d1{}, d2{}, d3{};
    assert(arena.queue->TryPop(&d0));
    assert(arena.queue->TryPop(&d1));
    assert(arena.queue->TryPop(&d2));
    assert(arena.queue->TryPop(&d3));
    assert(static_cast<EventAction>(d0.action) == EventAction::SINK_FINALIZE && d0.pipeline_id == 3);
    assert(static_cast<EventAction>(d1.action) == EventAction::SINK_COMBINE && d1.pipeline_id == 2);
    assert(static_cast<EventAction>(d2.action) == EventAction::OPERATOR_WORK && d2.pipeline_id == 1);
    assert(static_cast<EventAction>(d3.action) == EventAction::PIPELINE_RUN && d3.pipeline_id == 0);
}

static void TestConcurrentPartialWidthAndExclusiveGate() {
    class ExclusiveMockOp final : public ExecOperator {
    public:
        ExclusiveMockOp(int *init_count, int *released_count)
            : ExecOperator(ExecOperatorType::FILTER),
              init_count_(init_count),
              released_count_(released_count) {}
        bool RequiresExclusivePipelineRun() const override { return true; }
        void InitializeSharedOperatorState(ExecCtx &) override { ++(*init_count_); }
        void ReleaseAfterConsumerRun(ExecCtx &) override { ++(*released_count_); }
    private:
        int *init_count_;
        int *released_count_;
    };

    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    MockSourceOp src1(1, false);
    MockSourceOp src2(1, false);
    MockSourceOp src_excl(2, true);
    MockSinkOp sink0(4, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink1(4, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink2(4, {0, 0, false}, {0, 0, false}, true);
    int initialized = 0;
    int released = 0;
    ExclusiveMockOp excl_op(&initialized, &released);

    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0; p0->source = &src_excl; p0->sink = &sink0; p0->ops.push_back(&excl_op);
    auto p1 = std::make_unique<Pipeline>();
    p1->id = 1; p1->source = &src1; p1->sink = &sink1;
    auto p2 = std::make_unique<Pipeline>();
    p2->id = 2; p2->source = &src2; p2->sink = &sink2;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    lookup.Register(1, p1.get());
    lookup.Register(2, p2.get());
    pipes.push_back(std::move(p0));
    pipes.push_back(std::move(p1));
    pipes.push_back(std::move(p2));

    auto plan = BuildCompiledPlan(pipes);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());

    TaskDescriptor d_a{}, d_b{}, d_none{};
    assert(arena.queue->TryPop(&d_a));
    assert(arena.queue->TryPop(&d_b));
    assert(!arena.queue->TryPop(&d_none));
    assert(initialized == 0);

    sched.CompleteTask(d_a.event_id);
    sched.CompleteTask(d_b.event_id);
    assert(sched.Advance());
    assert(initialized == 1);
    assert(released == 0);

    TaskDescriptor e0{}, e1{};
    assert(arena.queue->TryPop(&e0) && e0.pipeline_id == 0);
    assert(arena.queue->TryPop(&e1) && e1.pipeline_id == 0);
    sched.CompleteTask(e0.event_id);
    sched.CompleteTask(e1.event_id);
    sched.Advance();
    assert(released == 1);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
}

static void TestMetaPipelineSharedSinkMultiWaveAndChainedJoins() {
    /* Models a chained Hybrid Hash Join plan without any 3*N Event assumption:
     *   Meta 0 (Build A): P0 (SEQ_SCAN -> BuildSinkA), events: RUN -> COMBINE -> FINALIZE -> OPERATOR_WORK (2 waves!)
     *   Meta 1 (Probe):   P1 (ProbeStream -> SharedAggSink)
     *                     P2 (MultiWaveJoinSourceA -> SharedAggSink, depends on P1)
     *                     P3 (MultiWaveJoinSourceB -> SharedAggSink, depends on P1, P2)
     *                     events: P1_RUN, P2_RUN, P3_RUN -> SINK_COMBINE -> SINK_FINALIZE (shared once!)
     */
    class MultiWaveBuildSink final : public ExecOperator {
    public:
        MultiWaveBuildSink() : ExecOperator(ExecOperatorType::HASH_JOIN) {}
        bool IsSink() const override { return true; }
        int MaxThreads(ExecCtx &) const override { return 4; }
        bool CombineIsTrivial() const override { return true; }
        SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &, uint32_t) const override { return {1, 1, false}; }
        OperatorWorkBatchPlan PlanNextOperatorWork(ExecCtx &, uint32_t max_workers) override {
            ++prep_wave;
            if (prep_wave == 1)
                return {1, 1, 11, false};
            if (prep_wave == 2)
                return {std::min<uint32_t>(max_workers, 3), std::min<uint32_t>(max_workers, 3), 12, false};
            return {};
        }
        int prep_wave = 0;
    };

    class MultiWaveJoinSource final : public ExecOperator {
    public:
        explicit MultiWaveJoinSource(bool *out_saturated_seen)
            : ExecOperator(ExecOperatorType::HASH_JOIN_SOURCE),
              saturated_seen_(out_saturated_seen) {}
        bool IsSource() const override { return true; }
        bool ParallelSource() const override { return true; }
        bool HasMultiWaveSource() const override { return true; }
        int MaxThreads(ExecCtx &) const override { return 4; }
        SourceWavePlan PlanNextSourceWave(ExecCtx &, uint32_t max_prep, uint32_t max_emit, bool saturated) override {
            if (saturated) {
                if (saturated_seen_ != nullptr)
                    *saturated_seen_ = true;
                return {};
            }
            ++wave;
            if (wave == 1)
                return {std::min<uint32_t>(max_prep, 2), std::min<uint32_t>(max_prep, 2), 21, /*is_stream_wave=*/false, false};
            if (wave == 2)
                return {std::min<uint32_t>(max_emit, 3), std::min<uint32_t>(max_emit, 3), 0, /*is_stream_wave=*/true, false};
            return {};
        }
        void ReleaseAfterConsumerRun(ExecCtx &) override { ++released_count; }
        int wave = 0;
        int released_count = 0;
    private:
        bool *saturated_seen_ = nullptr;
    };

    class SharedMetaSink final : public ExecOperator {
    public:
        SharedMetaSink() : ExecOperator(ExecOperatorType::HASH_AGGREGATE) {}
        bool IsSink() const override { return true; }
        int MaxThreads(ExecCtx &) const override { return 4; }
        SinkTaskPlan GetCombineTaskPlan(ExecCtx &, uint32_t used_slots) const override {
            ++combine_plan_calls;
            observed_used_slots = used_slots;
            return {used_slots, used_slots, false};
        }
        SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &, uint32_t) const override {
            ++finalize_plan_calls;
            return {1, 1, false};
        }
        mutable int combine_plan_calls = 0;
        mutable int finalize_plan_calls = 0;
        mutable uint32_t observed_used_slots = 0;
    };

    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;

    MockSourceOp build_src(2, true);
    MultiWaveBuildSink build_sink;
    MockSourceOp probe_src(4, true);
    bool src_b_saw_saturation = false;
    MultiWaveJoinSource join_src_a(nullptr);
    MultiWaveJoinSource join_src_b(&src_b_saw_saturation);
    SharedMetaSink shared_sink;

    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0; p0->source = &build_src; p0->sink = &build_sink;
    auto p1 = std::make_unique<Pipeline>();
    p1->id = 1; p1->source = &probe_src; p1->sink = &shared_sink;
    auto p2 = std::make_unique<Pipeline>();
    p2->id = 2; p2->source = &join_src_a; p2->sink = &shared_sink;
    auto p3 = std::make_unique<Pipeline>();
    p3->id = 3; p3->source = &join_src_b; p3->sink = &shared_sink;

    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    lookup.Register(1, p1.get());
    lookup.Register(2, p2.get());
    lookup.Register(3, p3.get());
    pipes.push_back(std::move(p0));
    pipes.push_back(std::move(p1));
    pipes.push_back(std::move(p2));
    pipes.push_back(std::move(p3));

    DependencyMap deps{{1, {0}}, {2, {0, 1}}, {3, {0, 1, 2}}};
    auto plan = BuildCompiledPlan(pipes, deps, {{0, true}});
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);

    /* 4 pipelines, 2 MetaPipelines, 9 explicit events (4 in Meta 0 + 5 in Meta 1) != 12! */
    assert(arena.control->meta_pipeline_count == 2);
    assert(arena.control->event_count == 9);
    auto *metas = static_cast<MetaPipelineShmState *>(
        dsa_get_address(nullptr, arena.control->meta_pipeline_states_root));
    pg_atomic_write_u32(&metas[1].used_slot_count, 3);

    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));
    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    /* 1. Meta 0: P0 RUN (2 tasks) -> FINALIZE (1 task) -> BuildPrep Wave 1 (1 task) -> BuildPrep Wave 2 (3 tasks). */
    assert(sched.Advance());
    for (int i = 0; i < 2; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 0 &&
               static_cast<EventAction>(d.action) == EventAction::PIPELINE_RUN);
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 0 &&
               static_cast<EventAction>(d.action) == EventAction::SINK_FINALIZE);
        /* P1 must still be blocked until BuildPrep OPERATOR_WORK completes! */
        TaskDescriptor none{};
        assert(!arena.queue->TryPop(&none));
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 0 &&
               static_cast<EventAction>(d.action) == EventAction::OPERATOR_WORK &&
               d.op_work_kind == 11 && d.generation == 1);
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    for (int i = 0; i < 3; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 0 &&
               static_cast<EventAction>(d.action) == EventAction::OPERATOR_WORK &&
               d.op_work_kind == 12 && d.generation == 2);
        sched.CompleteTask(d.event_id);
    }

    /* 2. Meta 1: P1 RUN (4 tasks) unblocks now that BuildPrep finished! */
    assert(sched.Advance());
    for (int i = 0; i < 4; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 1 &&
               static_cast<EventAction>(d.action) == EventAction::PIPELINE_RUN);
        sched.CompleteTask(d.event_id);
    }

    /* 3. P2 (MultiWaveJoinSourceA): Wave 1 = 2 OPERATOR_WORK tasks, Wave 2 = 3 PIPELINE_RUN tasks. */
    assert(sched.Advance());
    assert(shared_sink.combine_plan_calls == 0); /* Shared sink must NOT combine yet! */
    for (int i = 0; i < 2; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 2 &&
               static_cast<EventAction>(d.action) == EventAction::OPERATOR_WORK &&
               static_cast<EventStageRole>(d.stage_role) == EventStageRole::SOURCE &&
               d.op_work_kind == 21);
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    for (int i = 0; i < 3; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 2 &&
               static_cast<EventAction>(d.action) == EventAction::PIPELINE_RUN);
        sched.CompleteTask(d.event_id);
    }

    /* Simulate early saturation (e.g. LIMIT satisfied during P2) before P3 activates! */
    pg_atomic_write_u32(&metas[1].sink_saturated, 1);

    /* 4. P2 finishes -> P3 sees sink_saturated, finishes with 0 tasks (still calling ReleaseAfterConsumerRun),
     *    and Meta 1 runs SINK_COMBINE (3 used slots) -> SINK_FINALIZE (exactly once!). */
    assert(sched.Advance());
    assert(join_src_a.released_count == 1);
    assert(src_b_saw_saturation);
    assert(join_src_b.released_count == 1);
    assert(shared_sink.combine_plan_calls == 1);
    assert(shared_sink.observed_used_slots == 3);
    for (int i = 0; i < 3; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) &&
               static_cast<EventAction>(d.action) == EventAction::SINK_COMBINE);
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    assert(shared_sink.finalize_plan_calls == 1);
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) &&
               static_cast<EventAction>(d.action) == EventAction::SINK_FINALIZE);
        sched.CompleteTask(d.event_id);
    }
    sched.Advance();
    assert(shared_sink.finalize_plan_calls == 1);
    assert(pg_atomic_read_u32(&metas[1].finalized_once) == 1);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
}

static void TestTopologicalDrainFirstIndependentOfPipelineIdOrder() {
    TestArena arena(16, 1);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    MockSourceOp src(1, false);
    MockSinkOp sink0(1, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink1(1, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink2(1, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink3(1, {0, 0, false}, {0, 0, false}, true);
    auto make_pipe = [&](PipelineId id, MockSinkOp &sk) {
        auto p = std::make_unique<Pipeline>();
        p->id = id;
        p->source = &src;
        p->sink = &sk;
        return p;
    };
    pipes.push_back(make_pipe(0, sink0));
    pipes.push_back(make_pipe(1, sink1));
    pipes.push_back(make_pipe(2, sink2));
    pipes.push_back(make_pipe(3, sink3));

    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (auto &p : pipes)
        lookup.Register(p->id, p.get());

    DependencyMap deps{{0, {1, 2}}, {2, {3}}};
    auto plan = BuildCompiledPlan(pipes, deps);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);

    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    assert(events[2].distance_to_sink == 0);
    assert(events[0].distance_to_sink == 2);
    assert(events[3].distance_to_sink == 5);
    assert(events[6].distance_to_sink == 5);
    assert(events[9].distance_to_sink == 8);

    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));
    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    assert(sched.Advance());
    TaskDescriptor dFirst{}, dEmpty{};
    assert(arena.queue->TryPop(&dFirst));
    assert(!arena.queue->TryPop(&dEmpty));
    assert(dFirst.pipeline_id == 1);
    sched.CompleteTask(dFirst.event_id);

    const uint32_t expected_order[3] = {3, 2, 0};
    for (uint32_t exp_pid : expected_order) {
        assert(sched.Advance());
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d));
        assert(d.pipeline_id == exp_pid);
        sched.CompleteTask(d.event_id);
    }
    sched.Advance();
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
}

static void TestPipelineGraphBuilderGatesAndDependsOnMeta() {
    using pg_yaap::compiler_detail::PipelineGraphBuilder;

    /* 1. HASH_JOIN_SOURCE in build-result-scanning modes (RIGHT / FULL / BUILD_ANTI)
     *    must NEVER inherit upstream probe gate_channels, whereas INNER inherits them. */
    {
        PipelineGraphBuilder b;
        OpDescriptor scan_desc{};
        scan_desc.kind = OpKind::SEQ_SCAN;
        const uint32_t probe_pid = b.EmitLeafSource(scan_desc);
        const SharedChannelId gate_ch = b.AllocChannel(b.AllocOperatorId());
        b.AddGateChannel(probe_pid, gate_ch);

        OpDescriptor right_src{};
        right_src.kind = OpKind::HASH_JOIN_SOURCE;
        right_src.operator_id = b.AllocOperatorId();
        right_src.body.hash_join.join_mode = HashJoinMatchMode::RIGHT;
        const uint32_t right_child_pid = b.CreateChildSourcePipeline(probe_pid, right_src);
        assert(b.Pipeline(right_child_pid).gate_channels.empty());

        PipelineGraphBuilder b_inner;
        const uint32_t inner_probe = b_inner.EmitLeafSource(scan_desc);
        const SharedChannelId inner_gate = b_inner.AllocChannel(b_inner.AllocOperatorId());
        b_inner.AddGateChannel(inner_probe, inner_gate);
        OpDescriptor inner_src = right_src;
        inner_src.operator_id = b_inner.AllocOperatorId();
        inner_src.body.hash_join.join_mode = HashJoinMatchMode::INNER;
        const uint32_t inner_child = b_inner.CreateChildSourcePipeline(inner_probe, inner_src);
        assert(b_inner.Pipeline(inner_child).gate_channels.size() == 1 &&
               b_inner.Pipeline(inner_child).gate_channels[0] == inner_gate);
    }

    /* 2. Merged UNION ALL MetaPipeline: child source pipeline inherits ONLY the
     *    intersection of gate_channels across all upstream feeder pipelines. */
    {
        PipelineGraphBuilder b;
        OpDescriptor scan_desc{};
        scan_desc.kind = OpKind::SEQ_SCAN;
        const uint32_t p0 = b.EmitLeafSource(scan_desc);
        const uint32_t p1 = b.EmitLeafSource(scan_desc);
        const SharedChannelId ch_only_p0 = b.AllocChannel(b.AllocOperatorId());
        const SharedChannelId ch_both = b.AllocChannel(b.AllocOperatorId());
        b.AddGateChannel(p0, ch_only_p0);
        b.AddGateChannel(p0, ch_both);
        b.AddGateChannel(p1, ch_both);
        b.MergeMetaPipelinesIntoFirst({p0, p1});

        OpDescriptor inner_src{};
        inner_src.kind = OpKind::HASH_JOIN_SOURCE;
        inner_src.operator_id = b.AllocOperatorId();
        inner_src.body.hash_join.join_mode = HashJoinMatchMode::INNER;
        const uint32_t child_pid = b.CreateChildSourcePipeline(p0, inner_src);
        assert(b.Pipeline(child_pid).gate_channels.size() == 1 &&
               b.Pipeline(child_pid).gate_channels[0] == ch_both);
    }

    /* 3. DependsOnMeta detects transitive dependencies across MetaPipelines. */
    {
        PipelineGraphBuilder b;
        OpDescriptor scan_desc{};
        scan_desc.kind = OpKind::SEQ_SCAN;
        const uint32_t pa = b.EmitLeafSource(scan_desc);
        const uint32_t pb = b.EmitLeafSource(scan_desc);
        const uint32_t pc = b.EmitLeafSource(scan_desc);
        b.AddDependency(pb, pa);
        b.AddDependency(pc, pb);
        assert(b.DependsOnMeta(pc, pa));
        assert(b.DependsOnMeta(pb, pa));
        assert(!b.DependsOnMeta(pa, pc));
    }
}

static void TestPerPipelineConcurrencyCapAndExclusiveFlag() {
    using pg_yaap::compiler_detail::PipelineGraphBuilder;
    /* 1. PipelineGraphBuilder propagates cap/flags to all MetaPipeline members only. */
    {
        PipelineGraphBuilder b;
        OpDescriptor scan_desc{};
        scan_desc.kind = OpKind::SEQ_SCAN;
        OpDescriptor sink_desc{};
        sink_desc.kind = OpKind::OUTPUT;
        const uint32_t p_free = b.EmitLeafSource(scan_desc);
        b.SetSink(p_free, sink_desc);

        const uint32_t p_cap = b.EmitLeafSource(scan_desc);
        OpDescriptor child_src{};
        child_src.kind = OpKind::HASH_JOIN_SOURCE;
        child_src.body.hash_join.join_mode = HashJoinMatchMode::BUILD_SEMI;
        const uint32_t p_cap_child = b.CreateChildSourcePipeline(p_cap, child_src);
        b.SetMetaPipelineConcurrencyCap(p_cap, 1u, kPipelineFlagExclusiveRun);
        b.AddDependency(p_cap, p_free);
        b.SetSink(p_cap, sink_desc);

        auto plan = b.Finalize(p_cap_child);
        assert(!plan.empty());
        const auto *hdr = static_cast<const CompiledPlanHeader *>(plan.data());
        const PipelineSpec *pspecs = hdr->pipelines.Resolve(plan.data(), plan.size());
        assert(pspecs != nullptr && hdr->num_pipelines == 3);
        int free_seen = 0;
        int cap_seen = 0;
        for (uint32_t i = 0; i < hdr->num_pipelines; ++i) {
            if (pspecs[i].max_workers == 0) {
                assert(pspecs[i].flags == 0);
                ++free_seen;
            } else {
                assert(pspecs[i].max_workers == 1);
                assert(pspecs[i].flags == kPipelineFlagExclusiveRun);
                ++cap_seen;
            }
        }
        assert(free_seen == 1 && cap_seen == 2);
    }

    /* 2. TaskScheduler caps only the marked pipeline to 1 exclusive worker while
     *    upstream/sibling pipelines retain full parallelism. */
    {
        TestArena arena(16, 4);
        ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
        MockSourceOp src_parallel(4, true);
        MockSourceOp src_capped(4, true);
        MockSinkOp sink0(4, {0, 0, false}, {0, 0, false}, true);
        MockSinkOp sink1(4, {0, 0, false}, {0, 0, false}, true);

        auto p0 = std::make_unique<Pipeline>();
        p0->id = 0; p0->source = &src_parallel; p0->sink = &sink0;
        auto p1 = std::make_unique<Pipeline>();
        p1->id = 1; p1->source = &src_capped; p1->sink = &sink1;
        p1->max_workers = 1;
        p1->exclusive_run = true;

        std::vector<std::unique_ptr<Pipeline>> pipes;
        PipelineDsmLookup<Pipeline> lookup(nullptr);
        lookup.Register(0, p0.get());
        lookup.Register(1, p1.get());
        pipes.push_back(std::move(p0));
        pipes.push_back(std::move(p1));

        auto plan = BuildCompiledPlan(pipes);
        TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
        pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

        ExecCtx wctx{nullptr, nullptr, 0, arena.control};
        TaskScheduler sched(wctx, *arena.queue, lookup);
        assert(sched.Advance());

        /* drain_order_ visits p1 before p0 (higher event id tie-break), so
         * exclusive p1 starts first with exactly 1 task and blocks p0 even though
         * 3 workers remain idle. */
        TaskDescriptor d{};
        TaskDescriptor extra{};
        assert(arena.queue->TryPop(&d));
        assert(d.pipeline_id == 1);
        assert(!arena.queue->TryPop(&extra));
        assert(arena.control->active_exclusive_run == d.event_id);
        sched.CompleteTask(d.event_id);

        assert(sched.Advance());
        assert(arena.control->active_exclusive_run == INVALID_EVENT_ID);

        /* Once p1 completes, unconstrained p0 runs with all 4 parallel tasks. */
        int p0_tasks = 0;
        std::vector<TaskDescriptor> p0_descs;
        while (arena.queue->TryPop(&d)) {
            assert(d.pipeline_id == 0);
            ++p0_tasks;
            p0_descs.push_back(d);
        }
        assert(p0_tasks == 4);
        for (const auto &td : p0_descs)
            sched.CompleteTask(td.event_id);

        sched.Advance();
        assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
    }
}

static void TestSchedulerOwnerExceptionReleasesBusyAndWakesAll() {
    class ThrowingInitOp final : public ExecOperator {
    public:
        ThrowingInitOp() : ExecOperator(ExecOperatorType::FILTER) {}
        bool RequiresExclusivePipelineRun() const override { return true; }
        void InitializeSharedOperatorState(ExecCtx &) override {
            YAAP_ERROR("injected scheduler owner init failure");
        }
    };

    TestArena arena(16, 3);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    MockSourceOp src(2, true);
    MockSinkOp sink(2, {0, 0, false}, {1, 1, false}, true);
    ThrowingInitOp throwing_op;

    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0;
    p0->source = &src;
    p0->sink = &sink;
    p0->ops.push_back(&throwing_op);

    std::vector<std::unique_ptr<Pipeline>> pipes;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    pipes.push_back(std::move(p0));

    auto plan = BuildCompiledPlan(pipes);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    volatile bool caught = false;
    PG_TRY();
    {
        (void) sched.Advance();
    }
    PG_CATCH();
    {
        caught = true;
    }
    PG_END_TRY();

    assert(caught);
    assert(std::strstr(g_last_error, "injected scheduler owner init failure") != nullptr);
    assert(pg_atomic_read_u32(&arena.control->scheduler_busy) == 0);
    assert(arena.control->active_exclusive_run == INVALID_EVENT_ID);
    assert(pg_atomic_read_u32(&arena.control->shutdown_requested) == 1);
    assert(pg_atomic_read_u32(&arena.mock->leader_wakes) >= 1);
    assert(pg_atomic_read_u32(&arena.mock->worker_wakes) >= 3);
}

static void TestReleaseInvariantsAndUnderflowGuards() {
    TestArena arena(8, 2);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    MockSourceOp src(1, false);
    MockSinkOp sink(1, {0, 0, false}, {0, 0, false}, true);
    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0;
    p0->source = &src;
    p0->sink = &sink;

    std::vector<std::unique_ptr<Pipeline>> pipes;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    pipes.push_back(std::move(p0));

    auto plan = BuildCompiledPlan(pipes);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    /* 1. Out-of-range CompleteTask throws YaapPgError even under -DNDEBUG. */
    bool threw_oob = false;
    try {
        sched.CompleteTask(999u);
    } catch (const yaap::postgres::YaapPgError &e) {
        threw_oob = std::strstr(e.what(), "out of range") != nullptr;
    }
    assert(threw_oob);

    /* 2. Counter underflow in CompleteTask throws YaapPgError instead of wrapping to UINT32_MAX. */
    bool threw_underflow = false;
    try {
        sched.CompleteTask(0u);
    } catch (const yaap::postgres::YaapPgError &e) {
        threw_underflow = std::strstr(e.what(), "underflow") != nullptr;
    }
    assert(threw_underflow);

    /* 3. Corrupted successor state in FinishEvent raises an explicit error in Advance(). */
    TestArena arena2(8, 2);
    ExecCtx leader_ctx2{nullptr, nullptr, LEADER_WORKER_INDEX, arena2.control};
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx2);
    pg_atomic_write_membarrier_u32(&arena2.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));
    ExecCtx wctx2{nullptr, nullptr, 0, arena2.control};
    TaskScheduler sched2(wctx2, *arena2.queue, lookup);
    assert(sched2.Advance());
    TaskDescriptor d{};
    assert(arena2.queue->TryPop(&d));
    sched2.CompleteTask(d.event_id);
    auto *events2 = static_cast<EventShmState *>(dsa_get_address(nullptr, arena2.control->event_states_root));
    /* Corrupt successor dependency count to 0 before FinishEvent runs. */
    events2[1].dependencies_remaining = 0;
    volatile bool caught_bad_succ = false;
    PG_TRY();
    {
        (void) sched2.Advance();
    }
    PG_CATCH();
    {
        caught_bad_succ = true;
    }
    PG_END_TRY();
    assert(caught_bad_succ);
    assert(std::strstr(g_last_error, "invalid successor state") != nullptr);
    assert(pg_atomic_read_u32(&arena2.control->scheduler_busy) == 0);
}

static void TestMultiConsumerZeroRowGateShortCircuitReleaseOnce() {
    class RefCountedConsumerSource final : public ExecOperator {
    public:
        RefCountedConsumerSource(pg_atomic_uint32 *remaining,
                                 int *retire_calls,
                                 int *short_circuit_calls)
            : ExecOperator(ExecOperatorType::MATERIALIZE),
              remaining_(remaining),
              retire_calls_(retire_calls),
              short_circuit_calls_(short_circuit_calls) {}
        bool IsSource() const override { return true; }
        bool ParallelSource() const override { return true; }
        int MaxThreads(ExecCtx &) const override { return 2; }
        void OnPipelineShortCircuited(ExecCtx &) override { ++(*short_circuit_calls_); }
        void ReleaseAfterConsumerRun(ExecCtx &) override {
            const uint32_t prev = pg_atomic_fetch_sub_u32(remaining_, 1);
            if (prev == 0)
                YAAP_ERROR("remaining_consumers underflow");
            if (prev == 1)
                ++(*retire_calls_);
        }
    private:
        pg_atomic_uint32 *remaining_;
        int *retire_calls_;
        int *short_circuit_calls_;
    };

    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};

    pg_atomic_uint32 remaining_consumers;
    pg_atomic_init_u32(&remaining_consumers, 3);
    int retire_calls = 0;
    int short_circuit_calls = 0;

    SharedChannelState empty_gate_channel{};
    pg_atomic_init_u32(&empty_gate_channel.short_circuited_empty, 1);

    RefCountedConsumerSource c_normal(&remaining_consumers, &retire_calls, &short_circuit_calls);
    RefCountedConsumerSource c_zero_gated(&remaining_consumers, &retire_calls, &short_circuit_calls);
    RefCountedConsumerSource c_saturated(&remaining_consumers, &retire_calls, &short_circuit_calls);
    MockSinkOp sink_a(2, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink_b(2, {0, 0, false}, {0, 0, false}, true);
    MockSinkOp sink_c(2, {0, 0, false}, {0, 0, false}, true);

    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0;
    p0->source = &c_normal;
    p0->sink = &sink_a;

    auto p1 = std::make_unique<Pipeline>();
    p1->id = 1;
    p1->source = &c_zero_gated;
    p1->sink = &sink_b;
    p1->gate_channels.push_back(&empty_gate_channel);

    auto p2 = std::make_unique<Pipeline>();
    p2->id = 2;
    p2->source = &c_saturated;
    p2->sink = &sink_c;

    std::vector<std::unique_ptr<Pipeline>> pipes;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    lookup.Register(1, p1.get());
    lookup.Register(2, p2.get());
    pipes.push_back(std::move(p0));
    pipes.push_back(std::move(p1));
    pipes.push_back(std::move(p2));

    auto plan = BuildCompiledPlan(pipes, {{2, {0}}});
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    auto *metas = static_cast<MetaPipelineShmState *>(
        dsa_get_address(nullptr, arena.control->meta_pipeline_states_root));
    /* Pre-saturate MetaPipeline 2 (p2) so it short-circuits on activation. */
    pg_atomic_write_u32(&metas[2].sink_saturated, 1);

    pg_atomic_write_membarrier_u32(&arena.control->epoch_state, EpochStateValue(1u, EpochPhase::ACTIVE));
    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    assert(sched.Advance());
    /* p1 (zero-row gated) must have short-circuited and released its 1 ref immediately,
     * while p0 dispatches 2 normal tasks and p2 still waits on p0. */
    assert(pg_atomic_read_u32(&remaining_consumers) == 2);
    assert(retire_calls == 0);
    assert(short_circuit_calls == 1);

    for (int i = 0; i < 2; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && d.pipeline_id == 0);
        sched.CompleteTask(d.event_id);
    }
    TaskDescriptor none{};
    assert(!arena.queue->TryPop(&none));

    /* Advancing finishes p0 (releasing ref #2) and activates+finishes saturated p2
     * (releasing ref #3 and retiring the shared resource exactly once). */
    sched.Advance();
    assert(pg_atomic_read_u32(&remaining_consumers) == 0);
    assert(retire_calls == 1);
    assert(short_circuit_calls == 2);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
}

static void TestDirtyHandoffNonParticipatingLeaderNoTimeout() {
    /* Runs 80 multi-epoch iterations with a non-participating leader (which calls
     * Advance() only ONCE per wake before sleeping on leader_proc) and 3 workers
     * that sleep strictly on per-process latches with NO 1000ms timeout fallback.
     * Any lost scheduler_dirty handoff when leader or a worker releases
     * scheduler_busy would stall permanently and trip alarm(30). */
    constexpr int kWorkers = 3;
    constexpr uint32_t kEpochs = 80;
    constexpr uint32_t kChainDepth = 6;

    TestArena arena(8, kWorkers);
    arena.queue->EnableSleepTracking();

    std::vector<std::unique_ptr<Pipeline>> pipes;
    std::vector<std::unique_ptr<MockSourceOp>> srcs;
    std::vector<std::unique_ptr<MockSinkOp>> sinks;
    DependencyMap deps;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (uint32_t i = 0; i < kChainDepth; ++i) {
        srcs.push_back(std::make_unique<MockSourceOp>(2, true));
        sinks.push_back(std::make_unique<MockSinkOp>(
            2, SinkTaskPlan{0, 0, false}, SinkTaskPlan{1, 1, false}, true));
        auto p = std::make_unique<Pipeline>();
        p->id = i;
        p->source = srcs.back().get();
        p->sink = sinks.back().get();
        if (i > 0)
            deps[static_cast<PipelineId>(i)] = {static_cast<PipelineId>(i - 1)};
        lookup.Register(i, p.get());
        pipes.push_back(std::move(p));
    }
    auto plan = BuildCompiledPlan(pipes, deps);

    pid_t kids[kWorkers];
    for (int w = 0; w < kWorkers; ++w) {
        kids[w] = fork();
        assert(kids[w] >= 0);
        if (kids[w] == 0) {
            uint32_t local_epoch = 0;
            for (;;) {
                uint32_t target_epoch = 0;
                for (;;) {
                    pg_atomic_write_membarrier_u32(&arena.mock->proc_latches[w + 1], 0);
                    if (pg_atomic_read_u32(&arena.control->shutdown_requested) != 0)
                        break;
                    const uint32_t st = pg_atomic_read_membarrier_u32(&arena.control->epoch_state);
                    if (EpochStateIsActive(st) && EpochStateEpoch(st) > local_epoch) {
                        target_epoch = EpochStateEpoch(st);
                        break;
                    }
                    while (pg_atomic_read_membarrier_u32(&arena.mock->proc_latches[w + 1]) == 0)
                        sched_yield();
                }
                if (pg_atomic_read_u32(&arena.control->shutdown_requested) != 0 || target_epoch == 0)
                    break;

                pg_atomic_fetch_add_u32(&arena.control->workers_in_epoch, 1);
                if (pg_atomic_read_membarrier_u32(&arena.control->epoch_state) !=
                    EpochStateValue(target_epoch, EpochPhase::ACTIVE)) {
                    if (pg_atomic_sub_fetch_u32(&arena.control->workers_in_epoch, 1) == 0)
                        WakeProcessByPid(arena.control->leader_pid);
                    local_epoch = std::max(local_epoch, target_epoch);
                    continue;
                }
                local_epoch = target_epoch;

                ExecCtx wctx{nullptr, nullptr, w, arena.control};
                TaskScheduler sched(wctx, *arena.queue, lookup);
                for (;;) {
                    pg_atomic_write_membarrier_u32(&arena.mock->proc_latches[w + 1], 0);
                    if (!EpochStateIsActive(pg_atomic_read_membarrier_u32(&arena.control->epoch_state)))
                        break;
                    const bool adv = sched.Advance();
                    TaskDescriptor desc{};
                    if (!arena.queue->TryPop(&desc)) {
                        if (adv || sched.Advance())
                            continue;
                        if (!EpochStateIsActive(pg_atomic_read_membarrier_u32(&arena.control->epoch_state)) ||
                            pg_atomic_read_membarrier_u32(&arena.control->events_remaining) == 0)
                            break;
                        arena.queue->SetWorkerSleeping(static_cast<uint32_t>(w), true);
                        if (!EpochStateIsActive(pg_atomic_read_membarrier_u32(&arena.control->epoch_state)) ||
                            pg_atomic_read_membarrier_u32(&arena.control->events_remaining) == 0) {
                            arena.queue->SetWorkerSleeping(static_cast<uint32_t>(w), false);
                            break;
                        }
                        if (arena.queue->HasPendingTasks() || sched.Advance()) {
                            arena.queue->SetWorkerSleeping(static_cast<uint32_t>(w), false);
                            continue;
                        }
                        while (pg_atomic_read_membarrier_u32(&arena.mock->proc_latches[w + 1]) == 0)
                            sched_yield();
                        arena.queue->SetWorkerSleeping(static_cast<uint32_t>(w), false);
                        continue;
                    }
                    pg_atomic_fetch_add_u32(&arena.mock->total_tasks_executed, 1);
                    sched.CompleteTask(desc.event_id);
                }
                arena.queue->SetWorkerSleeping(static_cast<uint32_t>(w), false);
                if (pg_atomic_sub_fetch_u32(&arena.control->workers_in_epoch, 1) == 0)
                    WakeProcessByPid(arena.control->leader_pid);
            }
            _exit(0);
        }
    }

    auto *dsa_hdr = reinterpret_cast<FakeDsaHeader *>(g_dsa_base);
    const uint64_t base_dsa_off = pg_atomic_read_u64(&dsa_hdr->offset);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};

    for (uint32_t ep = 1; ep <= kEpochs; ++ep) {
        pg_atomic_write_u64(&dsa_hdr->offset, base_dsa_off);
        TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
        pg_atomic_write_membarrier_u32(&arena.control->epoch_state,
                                       EpochStateValue(ep, EpochPhase::ACTIVE));
        arena.queue->WakeRegisteredWorkers();

        TaskScheduler leader_sched(leader_ctx, *arena.queue, lookup);
        if (!leader_sched.Advance())
            arena.queue->WakeRegisteredWorkers();

        for (;;) {
            pg_atomic_write_membarrier_u32(&arena.mock->proc_latches[0], 0);
            if (pg_atomic_read_membarrier_u32(&arena.control->events_remaining) == 0)
                break;
            (void) leader_sched.Advance();
            if (pg_atomic_read_membarrier_u32(&arena.control->events_remaining) == 0)
                break;
            while (pg_atomic_read_membarrier_u32(&arena.mock->proc_latches[0]) == 0)
                sched_yield();
        }

        (void) pg_atomic_exchange_u32(&arena.control->epoch_state,
                                      EpochStateValue(ep, EpochPhase::IDLE));
        arena.queue->WakeRegisteredWorkers();
        while (pg_atomic_read_membarrier_u32(&arena.control->workers_in_epoch) != 0) {
            pg_atomic_write_membarrier_u32(&arena.mock->proc_latches[0], 0);
            if (pg_atomic_read_membarrier_u32(&arena.control->workers_in_epoch) == 0)
                break;
            while (pg_atomic_read_membarrier_u32(&arena.mock->proc_latches[0]) == 0)
                sched_yield();
        }
    }

    pg_atomic_write_membarrier_u32(&arena.control->shutdown_requested, 1);
    arena.queue->WakeRegisteredWorkers();
    for (pid_t kid : kids)
        WaitChildOk(kid);

    /* Each epoch has 6 pipelines * (2 RUN tasks + 1 FINALIZE task) = 18 tasks. */
    assert(pg_atomic_read_u32(&arena.mock->total_tasks_executed) == kEpochs * kChainDepth * 3u);
}

} /* namespace */

int main() {
    alarm(30);
    TestValidationErrors();
    TestDeepZeroTaskChain();
    TestDiamondAndSmallQueueMultiprocess();
    TestAbortBlocksSuccessorRelease();
    TestDispatchPriorityFinalizeCombineOpWorkRun();
    TestConcurrentPartialWidthAndExclusiveGate();
    TestMetaPipelineSharedSinkMultiWaveAndChainedJoins();
    TestTopologicalDrainFirstIndependentOfPipelineIdOrder();
    TestPipelineGraphBuilderGatesAndDependsOnMeta();
    TestPerPipelineConcurrencyCapAndExclusiveFlag();
    TestSchedulerOwnerExceptionReleasesBusyAndWakesAll();
    TestReleaseInvariantsAndUnderflowGuards();
    TestMultiConsumerZeroRowGateShortCircuitReleaseOnce();
    TestDirtyHandoffNonParticipatingLeaderNoTimeout();
    return 0;
}
