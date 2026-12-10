/* Test helper: execute a YAAP query in an ordinary dynamic background worker. */
#include "postgres.h"
#include "access/xact.h"
#include "executor/spi.h"
#include "fmgr.h"
#include "miscadmin.h"
#include "postmaster/bgworker.h"
#include "storage/ipc.h"
#include "utils/builtins.h"
#include "utils/snapmgr.h"

PG_MODULE_MAGIC;
PGDLLEXPORT void yaap_test_bgworker_main(Datum arg);
PG_FUNCTION_INFO_V1(yaap_test_start_bgworker);

Datum
yaap_test_start_bgworker(PG_FUNCTION_ARGS)
{
    char *module = text_to_cstring(PG_GETARG_TEXT_PP(0));
    char *yaap = text_to_cstring(PG_GETARG_TEXT_PP(1));
    char *schema = text_to_cstring(PG_GETARG_TEXT_PP(2));
    BackgroundWorker worker = {0};
    BackgroundWorkerHandle *handle;
    pid_t pid;

    if (strlen(yaap) + strlen(schema) + 2 > BGW_EXTRALEN || strlen(module) >= BGW_MAXLEN)
        ereport(ERROR, (errmsg("test library path too long")));
    worker.bgw_flags = BGWORKER_SHMEM_ACCESS | BGWORKER_BACKEND_DATABASE_CONNECTION;
    worker.bgw_start_time = BgWorkerStart_ConsistentState;
    worker.bgw_restart_time = BGW_NEVER_RESTART;
    snprintf(worker.bgw_library_name, BGW_MAXLEN, "%s", module);
    snprintf(worker.bgw_function_name, BGW_MAXLEN, "yaap_test_bgworker_main");
    snprintf(worker.bgw_name, BGW_MAXLEN, "yaap host function test");
    snprintf(worker.bgw_type, BGW_MAXLEN, "yaap host function test");
    snprintf(worker.bgw_extra, BGW_EXTRALEN, "%s\n%s", yaap, schema);
    worker.bgw_main_arg = ObjectIdGetDatum(MyDatabaseId);
    worker.bgw_notify_pid = MyProcPid;
    if (!RegisterDynamicBackgroundWorker(&worker, &handle))
        ereport(ERROR, (errmsg("cannot register test background worker")));
    if (WaitForBackgroundWorkerStartup(handle, &pid) != BGWH_STARTED)
        ereport(ERROR, (errmsg("test background worker did not start")));
    WaitForBackgroundWorkerShutdown(handle);
    PG_RETURN_VOID();
}

void
yaap_test_bgworker_main(Datum arg)
{
    char *sql;
    bool used_yaap = false;
    char *schema = strchr(MyBgworkerEntry->bgw_extra, '\n');
    if (schema == NULL)
        elog(ERROR, "test worker missing schema");
    *schema++ = '\0';

    BackgroundWorkerUnblockSignals();
    BackgroundWorkerInitializeConnectionByOid(DatumGetObjectId(arg), InvalidOid, 0);
    StartTransactionCommand();
    PushActiveSnapshot(GetTransactionSnapshot());
    if (SPI_connect() != SPI_OK_CONNECT)
        elog(ERROR, "test worker SPI connect failed");
    sql = psprintf("LOAD %s", quote_literal_cstr(MyBgworkerEntry->bgw_extra));
    if (SPI_execute(sql, false, 0) != SPI_OK_UTILITY)
        elog(ERROR, "test worker could not load YAAP");
    if (SPI_execute("SET pg_yaap.routing_mode = 'force'; SET pg_yaap.parallel_max_workers = 1; SET pg_yaap.leader_participation = on", false, 0) != SPI_OK_UTILITY)
        elog(ERROR, "test worker could not configure YAAP");
    sql = psprintf("EXPLAIN (COSTS OFF) SELECT %s.host_fn(v) FROM %s.input", quote_identifier(schema), quote_identifier(schema));
    if (SPI_execute(sql, false, 0) != SPI_OK_UTILITY)
        elog(ERROR, "test worker explain failed");
    for (uint64 i = 0; i < SPI_processed; ++i)
    {
        char *line = SPI_getvalue(SPI_tuptable->vals[i], SPI_tuptable->tupdesc, 1);
        if (line && strstr(line, "YAAP optimizer"))
            used_yaap = true;
    }
    if (!used_yaap)
        elog(ERROR, "test query did not use YAAP");
    sql = psprintf("SELECT %s.host_fn(v) FROM %s.input", quote_identifier(schema), quote_identifier(schema));
    if (SPI_execute(sql, true, 0) != SPI_OK_SELECT || SPI_processed != 1)
        elog(ERROR, "test host function query failed");
    char *result = SPI_getvalue(SPI_tuptable->vals[0], SPI_tuptable->tupdesc, 1);
    if (result == NULL || strcmp(result, "host:42") != 0)
        elog(ERROR, "test host function returned incorrect value");
    sql = psprintf("INSERT INTO %s.result VALUES (true)", quote_identifier(schema));
    if (SPI_execute(sql, false, 0) != SPI_OK_INSERT)
        elog(ERROR, "test result insert failed");
    SPI_finish();
    PopActiveSnapshot();
    CommitTransactionCommand();
    proc_exit(0);
}
