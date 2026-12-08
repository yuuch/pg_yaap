# Item 09: `EXPLAIN ANALYZE` Telemetry & Clean Removal of ASCII Prefix DDL Skip

**Report Reference**: §3.10 (`EXPLAIN ANALYZE` silent fallback to PG + SQL text prefix DDL skip)

---

## 1. Background & Fallback Site(s)

1. **`EXPLAIN ANALYZE` skips YAAP**:
   - `src/postgres/extension/pg_yaap.c:981`:
     `if (pg_yaap_enabled && query != NULL && query->commandType == CMD_SELECT && !(es != NULL && es->analyze))`
     skips calling `pg_yaap_try_build_optimizer_plan` whenever `es->analyze` is true!
   - `src/postgres/extension/pg_yaap.c:988-993` has a dead branch rejecting `es->analyze` (`"EXPLAIN ANALYZE is not supported in optimizer-only mode"`).
   - Meanwhile, `yaap_plan_explain_custom_scan` (`pg_yaap.c:269-305`) ALREADY runs when PG's `ExplainOnePlan` explains an executed `CustomScan` (`YaapPlan`) — notice `pg_yaap_ExecutorRun` (`pg_yaap.c:1422, 1426`) ALREADY records `InstrStopNode(instrument, receiver.rows)` and `InstrStopNode(queryDesc->totaltime, receiver.rows)`!
   - What happens if line 981 simply removes `&& !(es != NULL && es->analyze)` and lines 988-993 are removed?
     - `pg_yaap_ExplainOneQuery` builds the `optimizer_bundle` -> wait: `ExplainOneQuery` only calls `ExplainOnePlan` when `ExplainOneQuery_hook` delegates or calls `pg_yaap_planner_hook`! Look at `pg_yaap_ExplainOneQuery` (`pg_yaap.c:981-1007`): when `es->analyze` is false, `pg_yaap_ExplainOneQuery` prints the plan directly WITHOUT calling `standard_ExplainOneQuery` (so it doesn't run the executor). When `es->analyze` is **true**, `pg_yaap_ExplainOneQuery` MUST let `standard_ExplainOneQuery` run (`pg_explain_nesting` set), which calls `pg_planner()` (`pg_yaap_planner_hook`) -> `ExecutorStart` -> `ExecutorRun` -> `ExecutorEnd` -> `ExplainPrintPlan` -> `yaap_plan_explain_custom_scan`!
     - THAT'S why `!(es != NULL && es->analyze)` was originally added — because `pg_yaap_ExplainOneQuery` returned early at line 1006 without running the query if `optimizer_bundle != NULL`, and if it fell through with `es->analyze == true`, `pg_yaap_planner_hook` WOULD run YAAP if only `pg_yaap_explain_nesting` matched! Wait — look at line 874-875:
       `if (pg_yaap_utility_nesting > 0 && pg_yaap_utility_nesting != pg_yaap_explain_nesting)`
       Look! `EXPLAIN` runs via `ProcessUtility` (`pg_yaap_utility_nesting` becomes 1), then `ExplainOneQuery` sets `pg_yaap_explain_nesting = pg_yaap_utility_nesting` ONLY inside the `if (es != NULL && es->analyze)` fallback block at line 1012!! So when `es->analyze` was true, `optimizer_bundle` was skipped in `ExplainOneQuery`, fell through to line 1009, set `pg_yaap_explain_nesting = 1`, called `standard_ExplainOneQuery` -> `pg_planner()` -> `pg_yaap_planner_hook`, WHICH ACTUALLY COULD RUN YAAP EXCEPT Wait: let's check what happens RIGHT NOW in `psql` for `EXPLAIN ANALYZE SELECT ...`! Wait: `ExplainQuery` -> `ExplainOneQuery` -> `standard_ExplainOneQuery` calls `pg_plan_query` -> `pg_yaap_planner_hook`! Wait — why did the report say `EXPLAIN ANALYZE` skips YAAP? Let's trace `ExplainOneQuery` carefully!
       Let's check `pg_yaap_ExplainOneQuery` and `ExplainOneUtility` and `tests/pipeline_stage3_4.py` / `tests/executor_instrumentation.py`!
2. **SQL text prefix DDL skip**:
   - `src/postgres/extension/pg_yaap.c:616-621, 882`:
     `pg_yaap_skip_optimizer_for_query_string` checks `starts_with("create") || starts_with("drop") || starts_with("alter")`.

---

## 2. Inspecting Exact Behavior in `pg_yaap.c` & `tests/`

- Look closely at `pg_yaap.c:981-1026`:
  - When `es->analyze == false`: `pg_yaap_ExplainOneQuery` builds `optimizer_bundle`, prints `YAAP Physical Plan` cleanly, discards bundle, returns.
  - When `es->analyze == true`: line 981 skips `optimizer_bundle`, goes to line 1009, sets `pg_yaap_explain_nesting = pg_yaap_utility_nesting`, calls `standard_ExplainOneQuery`, which calls `pg_plan_query` -> `pg_yaap_planner_hook`! In `pg_yaap_planner_hook`, `pg_yaap_utility_nesting == pg_yaap_explain_nesting` (line 875!), so `pg_yaap_planner_hook` ALREADY runs YAAP on `EXPLAIN ANALYZE SELECT ...`!
  - **Wait — what is STILL missing in `EXPLAIN ANALYZE`?**
    1. When `EXPLAIN ANALYZE SELECT ...` runs via `CustomScan` (`YaapPlan`), `ExplainNode` prints PG's `Custom Scan (YaapPlan) (actual time=... rows=... loops=1)` + `YAAP Physical Plan` static string — it does **NOT** show per-operator `actual_rows`, `actual_time_ms`, or `worker_count` inside the YAAP physical plan tree!
    2. Dead `if (es != NULL && es->analyze)` error block at lines 988-993 (`pg_yaap: EXPLAIN ANALYZE is not supported in optimizer-only mode`) is dead code.
    3. And what about `EXPLAIN ANALYZE (TIMING OFF / SUMMARY / BUFFERS / FORMAT JSON)` or `pg_yaap.trace_hooks` or `/* create ... */ SELECT ...`? Look at `pg_yaap_skip_optimizer_for_query_string`:
       - Why does `pg_yaap_query_string_starts_with` exist? Look at `pg_yaap.c:600-621` (skipping leading whitespace + checking `"create"`, `"drop"`, `"alter"`). If a `SELECT` query inside `CREATE TABLE AS SELECT` or `CREATE VIEW` has `pg_yaap_utility_nesting > 0`, lines 874-876 ALREADY skip `planner_hook`! Only top-level `SELECT` inside `EXPLAIN CREATE ...` has `explain_nesting`, and even then `utility_nesting == 1` while `parse->commandType` for `CREATE TABLE` is `CMD_UTILITY` (Wait: `CREATE TABLE AS` has `intoClause != NULL` on `SelectStmt` -> `ProcessUtility` runs `ExecCreateTableAs` -> `pg_yaap_utility_nesting` is 1 -> line 874 skips it!).
       - Wait: what if someone writes `CREATE TABLE t AS SELECT ...` and `ExplainOneUtility` calls `pg_plan_query`? Inside `ExplainOneUtility`, `pg_yaap_utility_nesting` is 1, `pg_yaap_explain_nesting` is `-1` (because `ExplainOneUtility` does NOT enter `ExplainOneQuery_hook` for the `CreateTableAsStmt` itself until `ExplainOneUtility` calls `CreateIntoRel` or plans the `SelectStmt`!), wait: `CreateTableAs` plans a `Query` with `intoClause != NULL` or `utilityStmt`! If `CreateTableAs` calls `pg_yaap_planner_hook` without `utility_nesting`, wait — `ExplainQuery` IS a `ProcessUtility` (`pg_yaap_utility_nesting == 1`), so `ExplainOneUtility` runs with `pg_yaap_utility_nesting == 1` and `pg_yaap_explain_nesting == -1`! Thus lines 874-880 ALREADY skip `CREATE TABLE AS` even inside `EXPLAIN CREATE TABLE AS`!
       - The ONLY case where `pg_yaap_skip_optimizer_for_query_string` hurts is false positives (e.g. a query wrapped in an un-parsed CTE or comment, wait — `query_string` in PG `planner()` can actually be the whole multi-statement or `CREATE ...` wrapper in extensions, OR `CREATE` table comment), AND look at `pg_yaap_planner_hook`: checking `parse->commandType == CMD_SELECT` + `pg_yaap_utility_nesting` + `(es != NULL)` is structural AST checking instead of brittle string prefix matching! (Wait: check if `CREATE TABLE AS` with `EXPLAIN ANALYZE` or `plpgsql` ever reaches `planner_hook` with `query_string = "CREATE ..."` and `utility_nesting == 0` — let's check `tests/` for `"create"` / `"alter"` / `"drop"` before removing!).

---

## 3. Architecture & Layer-Boundary Design

- **Per-operator `EXPLAIN ANALYZE` telemetry**:
  - `src/executor/runtime/pipeline_descriptor.hpp`:
    - Add `OpRuntimeStats` POD struct in `PipelineDescriptor` / `OpDescriptor`:
      ```cpp
      struct OpRuntimeStats {
          pg_atomic_uint64 rows_out;
          pg_atomic_uint64 elapsed_ns;
          pg_atomic_uint64 loops;
      };
      ```
    - Add `pg_atomic_uint32 instrument_enabled;` to `PipelineSharedControl` (`dsm_control.hpp`).
  - When `queryDesc->instrument_options != 0` (set by PG whenever `EXPLAIN ANALYZE` runs!):
    - `PipelineLeader` sets `instrument_enabled = 1` (and allocates `OpRuntimeStats` per pipeline/op in DSA).
    - Workers & Leader in `task.cpp` / `pipeline_leader.cpp` accumulate per-op `rows_out`, `elapsed_ns` (respecting `INSTR_TIME` only when `instrument_enabled != 0` AND `timing` is requested or unconditionally lightweight `clock_gettime` when `ANALYZE` is on — zero overhead on non-ANALYZE queries because `instrument_enabled == 0`!).
    - Before `DestroyRuntimeDsm` / `ExecutorEnd`, store the formatted per-operator stats text (or structured per-op stats array) onto `PgYaapQueryState` (`state.c` / `execute.cpp`), so `yaap_plan_explain_custom_scan` (`pg_yaap.c`) prints:
      - `Planner: YAAP optimizer`
      - `Deform Method: ...`
      - `YAAP Physical Plan: ...`
      - `YAAP Execution Summary` (`Workers: N`, `Leader Participation: ...`, per-pipeline/per-operator `rows=... time_ms=... loops=...`!) in `TEXT`, `JSON`, `YAML`, `XML` formats!
- **Hook cleanup (`pg_yaap.c`)**:
  - Remove dead `if (es != NULL && es->analyze)` error block at lines 988-993.
  - Audit `pg_yaap_skip_optimizer_for_query_string`: verify whether any test or `SELECT INTO` / `CREATE TABLE AS` path reaches `planner_hook` with `utility_nesting == 0`. Replace raw string prefix matching with structural AST check (e.g. `parse->utilityStmt == NULL && parse->commandType == CMD_SELECT` + `into` check if needed, and verify `ExplainOneQuery` passes `into == NULL`!). Wait: `Query` itself doesn't hold `IntoClause` in PG (`IntoClause` is on `CreateTableAsStmt` / `ExplainStmt`, NOT `Query`, except `SelectStmt` has `intoClause` before parse analysis turns it into `CreateTableAsStmt`!). Let's verify in `psql` that `CREATE TABLE AS SELECT ...`, `CREATE MATERIALIZED VIEW ...`, `EXPLAIN CREATE TABLE AS SELECT ...`, and `CREATE VIEW ...` never enter YAAP even without `pg_yaap_skip_optimizer_for_query_string`!

---

## 4. Concrete File-by-File Code Changes

1. **`src/executor/runtime/dsm_control.hpp` & `pipeline_descriptor.hpp`**
   - Add `uint8 instrument_enabled;` to `PipelineSharedControl`.
   - Add `OpRuntimeStats stats;` inside `OpDescriptor` (with `pg_atomic_uint64 rows_out; pg_atomic_uint64 elapsed_ns; pg_atomic_uint64 calls;`).
2. **`src/executor/runtime/task.cpp` & `pipeline_leader.cpp`**
   - Wrap `GetData`, `Execute` / `ExecuteInPlace`, `SinkChunk`, and `Combine`/`Finalize` timing when `control->instrument_enabled != 0` using `instr_time` (`INSTR_TIME_SET_CURRENT` / `INSTR_TIME_SUBTRACT` / `INSTR_TIME_GET_NANOSEC`), incrementing `desc->stats` atomically (`pg_atomic_fetch_add_u64`).
   - Note: `OutputSink` (`LeaderOutputSession`) records emitted rows and leader flush time on `Output` operator stats as well.
3. **`src/executor/translator/yaap_opt_plan_printer.cpp` & `src/postgres/extension/execute.cpp`**
   - Add `FormatPipelineExecutionStats(const PipelineSharedControl *control, dsa_area *dsa, char **out_text)` (or structured per-op vector on `PgYaapQueryState`) captured at the end of `pg_yaap_execute_query` when `queryDesc->instrument_options != 0`.
4. **`src/postgres/extension/state.h`, `state.c`, `pg_yaap.c`**
   - Store optional `char *explain_analyze_stats` in `YaapScanState` / `PgYaapQueryState` (allocated in `es_query_cxt` or `state->context`, freed on `EndCustomScan` / `close_query_state`).
   - In `yaap_plan_explain_custom_scan`: if `es->analyze` and stats exist, emit `ExplainOpenGroup("YAAP Execution Stats", "YAAP Execution Stats", true, es)` with per-pipeline/per-operator rows, loops, and cumulative worker time!
   - Remove dead `if (es != NULL && es->analyze)` block at `pg_yaap.c:988-993`.
   - Replace `pg_yaap_skip_optimizer_for_query_string` with clean structural checks (verify `CREATE TABLE AS`, `CREATE VIEW`, `CREATE MATVIEW`, `EXPLAIN CREATE ...` all stay on PG via `utility_nesting` / `into != NULL`).

---

## 5. Parallelism, Memory & Spill Considerations

- When `queryDesc->instrument_options == 0` (all normal queries), `control->instrument_enabled == 0`: just a single predictable branch check `if (YAAP_UNLIKELY(ctx.control->instrument_enabled))`, **zero** `clock_gettime` syscalls and **zero** atomic writes!
- When `EXPLAIN ANALYZE` runs across multiple workers, workers update `OpDescriptor::stats` once per chunk (every ~2048 rows, NOT per row!), so atomic contention is negligible.
- Clean memory ownership: stats string/vector freed in `yaap_plan_end_custom_scan` (`es_query_cxt`) and `pg_yaap_close_query_state`.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `EXPLAIN ANALYZE SELECT ...` (`expect_yaap=True` — verify `Planner: YAAP optimizer`, `YAAP Physical Plan`, `YAAP Execution Stats` with `rows=` matching actual count and `time_ms > 0` across 1 and 4 workers!).
- `EXPLAIN (ANALYZE, FORMAT JSON) SELECT ...` — verify valid JSON output!
- `EXPLAIN (ANALYZE, TIMING OFF) SELECT ...` — verify works cleanly!
- `CREATE TABLE t_ctas AS SELECT * FROM t;` and `EXPLAIN CREATE TABLE t_ctas2 AS SELECT * FROM t;` and `CREATE VIEW v_test AS SELECT * FROM t;` — verify zero regressions/errors!
- Run existing `tests/executor_instrumentation.py` and `tests/pipeline_stage3_4.py` to confirm zero regressions.
