/* Test helper: execute a planned query with a snapshot older than the active one. */
#include "postgres.h"
#include "fmgr.h"
#include "executor/executor.h"
#include "executor/execdesc.h"
#include "nodes/extensible.h"
#include "tcop/dest.h"
#include "tcop/tcopprot.h"
#include "utils/builtins.h"
#include "utils/snapmgr.h"
#include "miscadmin.h"
#include <fcntl.h>
#include <unistd.h>

PG_MODULE_MAGIC;
PG_FUNCTION_INFO_V1(yaap_test_snapshot_mismatch);

typedef struct CountReceiver
{
    DestReceiver pub;
    int64 result;
    bool received;
} CountReceiver;

static bool
receive_count(TupleTableSlot *slot, DestReceiver *self)
{
    CountReceiver *receiver = (CountReceiver *) self;
    bool isnull;
    Datum value = slot_getattr(slot, 1, &isnull);
    if (isnull || receiver->received)
        elog(ERROR, "snapshot test expected one non-null count");
    receiver->result = DatumGetInt64(value);
    receiver->received = true;
    return true;
}
static void receiver_start(DestReceiver *self, int op, TupleDesc desc) { (void) self; (void) op; (void) desc; }
static void receiver_noop(DestReceiver *self) { (void) self; }

Datum
yaap_test_snapshot_mismatch(PG_FUNCTION_ARGS)
{
    char *sql = text_to_cstring(PG_GETARG_TEXT_PP(0));
    Snapshot old_snapshot = RegisterSnapshot(GetActiveSnapshot());
    CountReceiver receiver = {{receive_count, receiver_start, receiver_noop, receiver_noop, DestNone}, 0, false};
    List *raw, *queries;
    PlannedStmt *plan;
    QueryDesc *query_desc;

    /* Notify the parent after snapshot registration, then wait for its commit. */
    char *ready_path = text_to_cstring(PG_GETARG_TEXT_PP(2));
    char *resume_path = text_to_cstring(PG_GETARG_TEXT_PP(3));
    char token = 'x';
    int fd = open(ready_path, O_WRONLY);
    if (fd < 0 || write(fd, &token, 1) != 1 || close(fd) != 0)
        elog(ERROR, "snapshot test could not signal readiness: %m");
    fd = open(resume_path, O_RDONLY);
    if (fd < 0 || read(fd, &token, 1) != 1 || close(fd) != 0)
        elog(ERROR, "snapshot test could not await commit: %m");
    PushActiveSnapshot(GetLatestSnapshot());
    if (TransactionIdEquals(old_snapshot->xmax, GetActiveSnapshot()->xmax))
        elog(ERROR, "snapshot test failed to create distinct snapshots");
    raw = pg_parse_query(sql);
    queries = pg_analyze_and_rewrite_fixedparams(linitial_node(RawStmt, raw), sql, NULL, 0, NULL);
#if PG_VERSION_NUM >= 190000
    plan = pg_plan_query(linitial_node(Query, queries), sql, CURSOR_OPT_PARALLEL_OK, NULL, NULL);
#else
    plan = pg_plan_query(linitial_node(Query, queries), sql, CURSOR_OPT_PARALLEL_OK, NULL);
#endif
    if (PG_GETARG_BOOL(1) && (!IsA(plan->planTree, CustomScan) ||
        strcmp(((CustomScan *) plan->planTree)->methods->CustomName, "YaapPlan") != 0))
        elog(ERROR, "snapshot test expected YAAP CustomScan");
    query_desc = CreateQueryDesc(plan, sql, old_snapshot, InvalidSnapshot, &receiver.pub, NULL, NULL, 0);
    ExecutorStart(query_desc, 0);
#if PG_VERSION_NUM >= 180000
    ExecutorRun(query_desc, ForwardScanDirection, 0);
#else
    ExecutorRun(query_desc, ForwardScanDirection, 0, true);
#endif
    ExecutorFinish(query_desc);
    ExecutorEnd(query_desc);
    FreeQueryDesc(query_desc);
    PopActiveSnapshot();
    UnregisterSnapshot(old_snapshot);
    if (!receiver.received)
        elog(ERROR, "snapshot test received no result");
    PG_RETURN_INT64(receiver.result);
}
