/* Exercise the production TaskScheduler + DsmTaskQueue Event DAG protocol
 * with real PG atomics across forked processes in shared memory. */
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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include "runtime/dsm_control.hpp"
#include "runtime/dsm_task_queue.hpp"
#include "runtime/exec_operator.hpp"
#include "runtime/pipeline.hpp"
#include "runtime/pipeline_descriptor.hpp"
#include "runtime/pipeline_dsm_lookup.hpp"
#include "runtime/execution_trace.hpp"
#include "runtime/task_scheduler.hpp"

/* ---- Minimal PostgreSQL backend stubs ---- */

sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;

static PGPROC g_procs[8];
static pg_atomic_uint32 *g_leader_wakes = nullptr;
static pg_atomic_uint32 *g_worker_wakes = nullptr;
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
ErrorData *CopyErrorData(void) { return nullptr; }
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
    if (latch == &g_procs[0].procLatch && g_leader_wakes != nullptr)
        pg_atomic_fetch_add_u32(g_leader_wakes, 1);
    else if (g_worker_wakes != nullptr)
        pg_atomic_fetch_add_u32(g_worker_wakes, 1);
}

#undef fprintf
#undef snprintf
#undef vfprintf
#undef vsnprintf

void ExceptionalCondition(const char *cond, const char *file, int line) {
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

namespace pg_yaap::pipeline {

YaapTraceLocalState *g_yaap_trace_local = nullptr;
void YaapTraceRecordInstantImpl(YaapTraceEventType, YaapTraceCategory, uint32_t, uint32_t, uint64_t) noexcept {}

} /* namespace pg_yaap::pipeline */

using namespace pg_yaap::pipeline;

namespace {

struct SharedMockState {
    pg_atomic_uint32 leader_wakes;
    pg_atomic_uint32 worker_wakes;
    pg_atomic_uint32 run_done[64];
    pg_atomic_uint32 combine_done[64];
    pg_atomic_uint32 finalize_done[64];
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
        munmap(mem, total_bytes);
    }
};

using DependencyMap = std::unordered_map<PipelineId, std::vector<PipelineId>>;

static yaap::core::FrozenCompiledPlan BuildCompiledPlan(
    const std::vector<std::unique_ptr<Pipeline>> &pipelines,
    const DependencyMap &deps = {}) {
    yaap::core::CompiledPlanArenaBuilder arena;
    (void) arena.ReserveHeader<CompiledPlanHeader>();
    const auto pipes_slice = arena.AllocateSlice<PipelineSpec>(pipelines.size());
    uint32_t total_stages = 0;
    for (const auto &p : pipelines)
        total_stages += static_cast<uint32_t>(2 + p->ops.size());
    const auto stages_slice = arena.AllocateSlice<OpDescriptor>(total_stages);

    std::unordered_map<const ExecOperator *, OperatorId> op_ids;
    auto get_oid = [&](const ExecOperator *op) -> OperatorId {
        return op_ids.emplace(op, static_cast<OperatorId>(op_ids.size())).first->second;
    };
    StageId next_sid = 0;
    for (const auto &p : pipelines) {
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
        ps.depends_on = deps_slice;
        arena.MutableSlicePtr(pipes_slice)[p->id] = ps;
    }
    const uint32_t total_bytes = static_cast<uint32_t>(
        yaap::core::AlignedByteBuffer::AlignUp(arena.CurrentBytes(), yaap::core::kCompiledPlanAlignment));
    auto *hdr = arena.MutableHeader<CompiledPlanHeader>();
    hdr->magic = yaap::core::kCompiledPlanMagic;
    hdr->binary_abi_tag = kCompiledPlanBinaryAbiTag;
    hdr->total_bytes = total_bytes;
    hdr->max_alignment = static_cast<uint32_t>(yaap::core::kCompiledPlanAlignment);
    hdr->num_pipelines = static_cast<uint32_t>(pipelines.size());
    hdr->num_operators = static_cast<uint32_t>(op_ids.size());
    hdr->num_stages = total_stages;
    hdr->num_shared_channels = 0;
    hdr->num_runtime_filters = 0;
    hdr->_hdr_pad0 = 0;
    hdr->pipelines = pipes_slice;
    hdr->stages = stages_slice;
    hdr->channels = {};
    hdr->runtime_filters = {};
    return arena.Freeze();
}

static bool ExpectBuildError(
    const std::vector<std::unique_ptr<Pipeline>> &pipelines,
    const DependencyMap &deps,
    ExecCtx &ctx,
    const char *needle) {
    auto plan = BuildCompiledPlan(pipelines, deps);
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
        assert(ExpectBuildError(pipes, {{0, {1}}, {1, {0}}}, ctx, "cycle"));
    }

    /* 2. Out-of-range dependency. */
    {
        std::vector<std::unique_ptr<Pipeline>> pipes;
        auto p0 = std::make_unique<Pipeline>();
        p0->id = 0; p0->source = &src; p0->sink = &sink0;
        pipes.push_back(std::move(p0));
        assert(ExpectBuildError(pipes, {{0, {9}}}, ctx, "invalid pipeline dependency"));
    }

    /* 3. Duplicate sink operator shared by two pipelines. */
    {
        std::vector<std::unique_ptr<Pipeline>> pipes;
        auto p0 = std::make_unique<Pipeline>();
        p0->id = 0; p0->source = &src; p0->sink = &sink0;
        auto p1 = std::make_unique<Pipeline>();
        p1->id = 1; p1->source = &src; p1->sink = &sink0;
        pipes.push_back(std::move(p0));
        pipes.push_back(std::move(p1));
        assert(ExpectBuildError(pipes, {}, ctx, "shared by pipelines"));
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
        /* Zero combine and zero finalize tasks -> tests iterative zero-task completion. */
        sinks.push_back(std::make_unique<MockSinkOp>(1, SinkTaskPlan{0, 0, false}, SinkTaskPlan{0, 0, false}, true));
        auto p = std::make_unique<Pipeline>();
        p->id = i;
        p->source = srcs.back().get();
        p->sink = sinks.back().get();
        if (i > 0) {
            /* Duplicate dependency edge must be coalesced to indegree 1. */
            const PipelineId prev = static_cast<PipelineId>(i - 1);
            deps[static_cast<PipelineId>(i)] = {prev, prev};
        }
        lookup.Register(i, p.get());
        pipes.push_back(std::move(p));
    }
    auto plan = BuildCompiledPlan(pipes, deps);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    assert(events[3].dependencies_remaining == 1); /* Coalesced duplicate edge. */

    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);
    ExecCtx worker_ctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler scheduler(worker_ctx, *arena.queue, lookup);

    uint32_t completed_runs = 0;
    while (pg_atomic_read_membarrier_u32(&arena.control->events_remaining) > 0) {
        scheduler.Advance();
        TaskDescriptor desc{};
        if (arena.queue->TryPop(&desc)) {
            assert(static_cast<TaskKind>(desc.kind) == TaskKind::RUN);
            assert(desc.pipeline_id == completed_runs);
            ++completed_runs;
            scheduler.CompleteTask(desc.event_id);
        }
    }
    assert(completed_runs == kDepth);
    assert(pg_atomic_read_u32(&arena.mock->leader_wakes) == 1);
}

static void TestDiamondAndSmallQueueMultiprocess() {
    /* Diamond + fan-in/fan-out with 4 forked workers and a tiny 2-slot queue!
     *   P0 (root, 4 RUN, 8 partitioned COMBINE, 4 partitioned FINALIZE)
     *   P1 (depends on P0, 4 RUN, 0 COMBINE, 1 FINALIZE)
     *   P2 (depends on P0, 4 RUN, 4 COMBINE, 1 FINALIZE)
     *   P3 (fan-in depends on P1 and P2, 4 RUN, 0 COMBINE, 1 FINALIZE)
     */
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

    auto plan = BuildCompiledPlan(pipes, deps);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);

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

                /* Verify upstream dependency ordering strictly held. */
                if (static_cast<TaskKind>(desc.kind) == TaskKind::RUN) {
                    if (pid == 1 || pid == 2)
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[0]) == 4);
                    if (pid == 3) {
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[1]) == 1);
                        assert(pg_atomic_read_membarrier_u32(&arena.mock->finalize_done[2]) == 1);
                    }
                    pg_atomic_fetch_add_u32(&arena.mock->run_done[pid], 1);
                } else if (static_cast<TaskKind>(desc.kind) == TaskKind::COMBINE) {
                    assert(pg_atomic_read_membarrier_u32(&arena.mock->run_done[pid]) == kWorkers);
                    pg_atomic_fetch_add_u32(&arena.mock->combine_done[pid], 1);
                } else if (static_cast<TaskKind>(desc.kind) == TaskKind::FINALIZE) {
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

    /* Expected total tasks:
     * P0: 4 RUN + 8 COMBINE + 4 FINALIZE = 16
     * P1: 4 RUN + 0 COMBINE + 1 FINALIZE = 5
     * P2: 4 RUN + 4 COMBINE + 1 FINALIZE = 9
     * P3: 4 RUN + 0 COMBINE + 1 FINALIZE = 5
     * Total = 35. */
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
    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());
    TaskDescriptor desc{};
    assert(arena.queue->TryPop(&desc) && desc.pipeline_id == 0);

    /* Abort before completing P0's RUN; successor P1 must never become ready. */
    pg_atomic_write_u32(&arena.control->shutdown_requested, 1);
    assert(!sched.Advance());
    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    assert(events[3].phase == SharedEventPhase::WAITING);
    assert(events[3].dependencies_remaining == 1);
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 6);
}

static void TestDispatchPriorityFinalizeCombineRun() {
    /* Three independent pipelines:
     *   P0: 1 RUN, 0 COMBINE, 1 FINALIZE  -> will be advanced to RUNNING FINALIZE
     *   P1: 1 RUN, 1 COMBINE, 1 FINALIZE  -> will be advanced to RUNNING COMBINE
     *   P2: 2 RUN, 0 COMBINE, 1 FINALIZE  -> has RUN still pending when P0 FINALIZE & P1 COMBINE become ready
     * Verify that DispatchReadyTasks enqueues FINALIZE before COMBINE before RUN. */
    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    MockSourceOp src_p0(1, false);
    MockSourceOp src_p1(1, false);
    MockSourceOp src_p2(2, true);
    MockSinkOp sink_p0(1, {0, 0, false}, {1, 1, false}, true);
    MockSinkOp sink_p1(1, {1, 1, true}, {1, 1, false}, false);
    MockSinkOp sink_p2(2, {0, 0, false}, {1, 1, false}, true);
    auto make_pipe = [](PipelineId id, MockSourceOp &src, MockSinkOp &sink) {
        auto p = std::make_unique<Pipeline>();
        p->id = id; p->source = &src; p->sink = &sink;
        return p;
    };
    pipes.push_back(make_pipe(0, src_p0, sink_p0));
    pipes.push_back(make_pipe(1, src_p1, sink_p1));
    pipes.push_back(make_pipe(2, src_p2, sink_p2));
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    for (auto &p : pipes)
        lookup.Register(p->id, p.get());

    auto plan = BuildCompiledPlan(pipes);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);

    /* Manually place P2 RUN (id 6), P1 COMBINE (id 4), P0 FINALIZE (id 2) in RUNNING
     * with un-dispatched tasks, plus give P2 a higher EventId so linear scan would pick RUN last,
     * and also add P3 (id 9) with RUN=1 before P0? Better: put P0=RUN, P1=COMBINE, P2=FINALIZE
     * so linear EventId order (0, 4, 8) is the EXACT OPPOSITE of priority order (8, 4, 0)! */
    auto *events = static_cast<EventShmState *>(dsa_get_address(nullptr, arena.control->event_states_root));
    /* Reset P0..P2 to test reverse EventId order:
     *   id 0 (P0 RUN):      RUNNING, 1 task remaining
     *   id 4 (P1 COMBINE):  RUNNING, 1 task remaining
     *   id 8 (P2 FINALIZE): RUNNING, 1 task remaining */
    for (EventId id = 0; id < arena.control->event_count; ++id) {
        events[id].phase = SharedEventPhase::FINISHED;
        events[id].dependencies_remaining = 0;
        events[id].task_count = 0;
        events[id].next_task = 0;
        pg_atomic_write_u32(&events[id].tasks_remaining, 0);
        pg_atomic_write_u32(&events[id].tasks_in_flight, 0);
    }
    auto arm = [&](EventId id) {
        events[id].phase = SharedEventPhase::RUNNING;
        events[id].task_count = 1;
        events[id].max_concurrency = 1;
        events[id].next_task = 0;
        pg_atomic_write_u32(&events[id].tasks_remaining, 1);
    };
    arm(0); /* P0 RUN */
    arm(4); /* P1 COMBINE */
    arm(8); /* P2 FINALIZE */

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());

    TaskDescriptor d0{}, d1{}, d2{};
    assert(arena.queue->TryPop(&d0));
    assert(arena.queue->TryPop(&d1));
    assert(arena.queue->TryPop(&d2));
    assert(static_cast<TaskKind>(d0.kind) == TaskKind::FINALIZE && d0.pipeline_id == 2);
    assert(static_cast<TaskKind>(d1.kind) == TaskKind::COMBINE && d1.pipeline_id == 1);
    assert(static_cast<TaskKind>(d2.kind) == TaskKind::RUN && d2.pipeline_id == 0);
}

static void TestConcurrentPartialWidthAndExclusiveGate() {
    class ExclusiveMockOp final : public ExecOperator {
    public:
        ExclusiveMockOp(int *activated_count, int *released_count)
            : ExecOperator(ExecOperatorType::FILTER),
              activated_count_(activated_count),
              released_count_(released_count) {}
        bool RequiresExclusivePipelineRun() const override { return true; }
        void ActivateOperatorRun(ExecCtx &, uint32_t) override { ++(*activated_count_); }
        void ReleaseAfterConsumerRun(ExecCtx &) override { ++(*released_count_); }
    private:
        int *activated_count_;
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
    int activated = 0;
    int released = 0;
    ExclusiveMockOp excl_op(&activated, &released);

    /* P0 (exclusive, 2 tasks), P1 (1 task), P2 (1 task).
     * Reverse EventId scan sees P2 (1/4 workers), P1 (2/4 workers) -> both
     * activate concurrently! P0 is exclusive while P1/P2 are running -> waits! */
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
    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);
    assert(sched.Advance());

    /* Both P1 and P2 RUN tasks should be enqueued concurrently; P0 waits. */
    TaskDescriptor d_a{}, d_b{}, d_none{};
    assert(arena.queue->TryPop(&d_a));
    assert(arena.queue->TryPop(&d_b));
    assert(!arena.queue->TryPop(&d_none));
    assert(activated == 0);

    sched.CompleteTask(d_a.event_id);
    sched.CompleteTask(d_b.event_id);
    assert(sched.Advance());
    assert(activated == 1);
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

static void TestMultiStageOperatorRunWaves() {
    class MultiStageMockOp final : public ExecOperator {
    public:
        MultiStageMockOp() : ExecOperator(ExecOperatorType::FILTER) {}
        OperatorSubStagePlan NextPreStreamSubStage(ExecCtx &, uint32_t max_workers) override {
            if (pre_step++ == 0)
                return {RunSubKind::OP_PREPARE, std::min<uint32_t>(max_workers, 3)};
            return {RunSubKind::STREAM_SOURCE, 0};
        }
        OperatorSubStagePlan NextPostStreamSubStage(ExecCtx &, uint32_t max_prep, uint32_t max_emit) override {
            ++post_step;
            if (post_step == 1)
                return {RunSubKind::OP_PREPARE, std::min<uint32_t>(max_prep, 2)};
            if (post_step == 2)
                return {RunSubKind::OP_DRAIN, std::min<uint32_t>(max_emit, 4)};
            return {RunSubKind::STREAM_SOURCE, 0};
        }
        int pre_step = 0;
        int post_step = 0;
    };

    class RecordCombineSinkOp final : public ExecOperator {
    public:
        RecordCombineSinkOp() : ExecOperator(ExecOperatorType::HASH_AGGREGATE) {}
        bool IsSink() const override { return true; }
        int MaxThreads(ExecCtx &) const override { return 4; }
        SinkTaskPlan GetCombineTaskPlan(ExecCtx &, uint32_t run_tasks) const override {
            observed_run_tasks = run_tasks;
            return {1, 1, false};
        }
        SinkTaskPlan GetFinalizeTaskPlan(ExecCtx &, uint32_t) const override { return {1, 1, false}; }
        mutable uint32_t observed_run_tasks = 0;
    };

    TestArena arena(16, 4);
    ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, arena.control};
    std::vector<std::unique_ptr<Pipeline>> pipes;
    /* Source is non-parallel (stream_task_count = 1), while OP_DRAIN emits up to 4 tasks! */
    MockSourceOp src(1, false);
    MultiStageMockOp stage_op;
    RecordCombineSinkOp sink;
    auto p0 = std::make_unique<Pipeline>();
    p0->id = 0;
    p0->source = &src;
    p0->ops.push_back(&stage_op);
    p0->sink = &sink;
    PipelineDsmLookup<Pipeline> lookup(nullptr);
    lookup.Register(0, p0.get());
    pipes.push_back(std::move(p0));

    auto plan = BuildCompiledPlan(pipes);
    TaskScheduler::BuildEvents(plan.data(), plan.size(), leader_ctx);
    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);

    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    /* Wave 1: Pre-stream OP_PREPARE (3 tasks). */
    assert(sched.Advance());
    for (uint32_t i = 0; i < 3; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d));
        assert(static_cast<TaskKind>(d.kind) == TaskKind::RUN);
        assert(static_cast<RunSubKind>(d.sub_kind) == RunSubKind::OP_PREPARE);
        assert(d.stage_op == 0 && d.task_index == i);
        sched.CompleteTask(d.event_id);
    }
    TaskDescriptor empty{};
    assert(!arena.queue->TryPop(&empty));

    /* Wave 2: STREAM_SOURCE (1 task because src is non-parallel). */
    assert(sched.Advance());
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d));
        assert(static_cast<RunSubKind>(d.sub_kind) == RunSubKind::STREAM_SOURCE);
        sched.CompleteTask(d.event_id);
    }

    /* Wave 3: Post-stream OP_PREPARE (2 tasks). */
    assert(sched.Advance());
    for (uint32_t i = 0; i < 2; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d));
        assert(static_cast<RunSubKind>(d.sub_kind) == RunSubKind::OP_PREPARE);
        sched.CompleteTask(d.event_id);
    }

    /* Wave 4: Post-stream OP_DRAIN (4 tasks -> updates sink_task_count to 4!). */
    assert(sched.Advance());
    for (uint32_t i = 0; i < 4; ++i) {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d));
        assert(static_cast<RunSubKind>(d.sub_kind) == RunSubKind::OP_DRAIN);
        sched.CompleteTask(d.event_id);
    }

    /* RUN finishes -> COMBINE sees sink_task_count == 4 -> FINALIZE finishes! */
    assert(sched.Advance());
    assert(sink.observed_run_tasks == 4);
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && static_cast<TaskKind>(d.kind) == TaskKind::COMBINE);
        sched.CompleteTask(d.event_id);
    }
    assert(sched.Advance());
    {
        TaskDescriptor d{};
        assert(arena.queue->TryPop(&d) && static_cast<TaskKind>(d.kind) == TaskKind::FINALIZE);
        sched.CompleteTask(d.event_id);
    }
    sched.Advance();
    assert(pg_atomic_read_u32(&arena.control->events_remaining) == 0);
}

static void TestTopologicalDrainFirstIndependentOfPipelineIdOrder() {
    /* Mirrors PipelineGraphBuilder::Finalize's pre-order DFS numbering where
     * root output pipeline gets id 0 and deeper upstream leaves get larger ids:
     *   P0 (root consumer, dist=0) depends on {P1, P2}
     *   P1 (ready consumer branch, dist=1, RUN EventId=3) depends on {}
     *   P2 (intermediate branch, dist=1) depends on {P3}
     *   P3 (deeper upstream leaf, dist=2, RUN EventId=9) depends on {}
     * With 1 worker slot, true drain-first MUST activate P1 (dist=1, EventId=3)
     * BEFORE P3 (dist=2, EventId=9), even though P3 has a larger EventId. */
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
    /* Each pipeline spans 3 events (RUN -> COMBINE -> FINALIZE), so P0 FINALIZE (id 2)
     * is at distance 0, P0 RUN (id 0) at 2, P1/P2 RUN (id 3/6) at 5, P3 RUN (id 9) at 8. */
    assert(events[2].distance_to_sink == 0);
    assert(events[0].distance_to_sink == 2);
    assert(events[3].distance_to_sink == 5);
    assert(events[6].distance_to_sink == 5);
    assert(events[9].distance_to_sink == 8);

    pg_atomic_write_membarrier_u32(&arena.control->scheduler_started, 1);
    ExecCtx wctx{nullptr, nullptr, 0, arena.control};
    TaskScheduler sched(wctx, *arena.queue, lookup);

    /* First activation with 1 worker MUST pick P1 (dist=1) ahead of P3 (dist=2). */
    assert(sched.Advance());
    TaskDescriptor dFirst{}, dEmpty{};
    assert(arena.queue->TryPop(&dFirst));
    assert(!arena.queue->TryPop(&dEmpty));
    assert(dFirst.pipeline_id == 1);
    sched.CompleteTask(dFirst.event_id);

    /* Next activation picks P3 (dist=2), then P2 (dist=1), then P0 (dist=0). */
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

} /* namespace */

int main() {
    alarm(30);
    TestValidationErrors();
    TestDeepZeroTaskChain();
    TestDiamondAndSmallQueueMultiprocess();
    TestAbortBlocksSuccessorRelease();
    TestDispatchPriorityFinalizeCombineRun();
    TestConcurrentPartialWidthAndExclusiveGate();
    TestMultiStageOperatorRunWaves();
    TestTopologicalDrainFirstIndependentOfPipelineIdOrder();
    return 0;
}
