/* Test-only hooks that observe ExecutorRun instrumentation and memory context. */
#include "postgres.h"
#include "executor/executor.h"
#include "executor/instrument.h"
#include "fmgr.h"
#include "utils/memutils.h"

PG_MODULE_MAGIC;
void _PG_init(void);
void _PG_fini(void);
static ExecutorStart_hook_type previous_start;
static ExecutorRun_hook_type previous_run;

typedef struct ProbeReceiver
{
    DestReceiver receiver;
    DestReceiver *target;
    MemoryContext query_context;
    bool query_context_seen;
} ProbeReceiver;

static bool
probe_receive(TupleTableSlot *slot, DestReceiver *self)
{
    ProbeReceiver *probe = (ProbeReceiver *) self;
    MemoryContext context;
    for (context = CurrentMemoryContext; context != NULL; context = MemoryContextGetParent(context))
        if (context == probe->query_context)
            probe->query_context_seen = true;
    return probe->target->receiveSlot(slot, probe->target);
}
static void probe_start(DestReceiver *self, int op, TupleDesc desc)
{
    ProbeReceiver *probe = (ProbeReceiver *) self;
    probe->target->rStartup(probe->target, op, desc);
}
static void probe_shutdown(DestReceiver *self)
{
    ProbeReceiver *probe = (ProbeReceiver *) self;
    probe->target->rShutdown(probe->target);
}
static bool is_probe(QueryDesc *qd)
{
    return qd->sourceText != NULL && strstr(qd->sourceText, "yaap_instrument_probe") != NULL;
}
static void probe_executor_start(QueryDesc *qd, int eflags)
{
    if (previous_start) previous_start(qd, eflags); else standard_ExecutorStart(qd, eflags);
#if PG_VERSION_NUM >= 190000
    if (is_probe(qd) && qd->query_instr == NULL)
    {
        MemoryContext old = MemoryContextSwitchTo(qd->estate->es_query_cxt);
        qd->query_instr = InstrAlloc(INSTRUMENT_TIMER);
        MemoryContextSwitchTo(old);
    }
#else
    if (is_probe(qd) && qd->totaltime == NULL)
    {
        MemoryContext old = MemoryContextSwitchTo(qd->estate->es_query_cxt);
        qd->totaltime = InstrAlloc(1, INSTRUMENT_TIMER, false);
        MemoryContextSwitchTo(old);
    }
#endif
}
#if PG_VERSION_NUM >= 180000
static void probe_executor_run(QueryDesc *qd, ScanDirection direction, uint64 count)
#define PROBE_CALL_RUN(fn) (fn)(qd, direction, count)
#else
static void probe_executor_run(QueryDesc *qd, ScanDirection direction, uint64 count, bool execute_once)
#define PROBE_CALL_RUN(fn) (fn)(qd, direction, count, execute_once)
#endif
{
    if (is_probe(qd))
    {
        DestReceiver *original = qd->dest;
        ProbeReceiver probe = {{0}, original, qd->estate->es_query_cxt, false};
        probe.receiver.receiveSlot = probe_receive;
        probe.receiver.rStartup = probe_start;
        probe.receiver.rShutdown = probe_shutdown;
        probe.receiver.mydest = original->mydest;
        qd->dest = &probe.receiver;
        PG_TRY();
        {
            double elapsed;
            if (previous_run) PROBE_CALL_RUN(previous_run); else PROBE_CALL_RUN(standard_ExecutorRun);
#if PG_VERSION_NUM >= 190000
            elapsed = INSTR_TIME_GET_DOUBLE(qd->query_instr->total);
#else
            elapsed = INSTR_TIME_GET_DOUBLE(qd->totaltime->counter);
#endif
            elog(NOTICE, "yaap_instrument_probe elapsed=%.9f processed=" UINT64_FORMAT " total=" UINT64_FORMAT " context=%d",
                 elapsed, qd->estate->es_processed,
#if PG_VERSION_NUM >= 160000
                 qd->estate->es_total_processed,
#else
                 qd->estate->es_processed,
#endif
                 (int) probe.query_context_seen);
        }
        PG_FINALLY();
        {
            qd->dest = original;
        }
        PG_END_TRY();
    }
    else if (previous_run) PROBE_CALL_RUN(previous_run);
    else PROBE_CALL_RUN(standard_ExecutorRun);
}
void _PG_init(void)
{
    previous_start = ExecutorStart_hook;
    ExecutorStart_hook = probe_executor_start;
    previous_run = ExecutorRun_hook;
    ExecutorRun_hook = probe_executor_run;
}
void _PG_fini(void)
{
    ExecutorStart_hook = previous_start;
    ExecutorRun_hook = previous_run;
}
