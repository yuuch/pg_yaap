# Item 12: PostgreSQL 18 `VIRTUAL` Generated Columns & `TEMP TABLE` (Leader-Only)

**Report Reference**: §5.1 (PG 18 `VIRTUAL` generated columns) + §5.2 (`TEMP TABLE` scanning)

---

## 1. Background & Fallback Site(s)

1. **PG 18 `VIRTUAL` generated columns**:
   - `src/postgres/binding/query_binder.cpp:2006-2038`:
     Rejects scanning any table where a `VIRTUAL` generated column (`ATTRIBUTE_GENERATED_VIRTUAL`) is present in `perminfo->selectedCols` (or when `perminfo == nullptr`).
   - Cause: PG 18 stores `NULL` placeholders for virtual columns in the physical Heap tuple and only expands them later inside `standard_planner()` via `expand_virtual_generated_columns()`, which runs *after* `pg_yaap_planner_hook`.
2. **`TEMP TABLE`**:
   - `src/postgres/binding/query_binder.cpp:1997-1998`:
     `if (rel->rd_rel->relpersistence == RELPERSISTENCE_TEMP) throw yaap::UnsupportedQueryException("Temporary tables cannot be scanned by parallel workers");`
   - Cause: PG temporary tables live in leader-private `LocalBuffer` memory (`smgr` local buffers), which `bgworker` processes cannot access. Meanwhile `pipeline_leader.cpp:360-383` ALREADY supports `state->requires_leader_only` (which forces `control->num_workers = 1` and `target_bgworkers = 0`).

---

## 2. PostgreSQL Semantics & Edge Cases

### Part A: `VIRTUAL` Generated Columns (PG 18)
1. **`build_generation_expression(Relation rel, AttrNumber attno)`**:
   - Available in PG 18 (`catalog/pg_attrdef.h` / `rewrite/rewriteHandler.h`).
   - Returns the raw `Node *` expression for column `attno` with all table column references having `varno = 1`, `varlevelsup = 0`!
   - **Important**: When expanding a `Var` referencing `(var->varno, var->varattno)` (possibly at `var->varlevelsup > 0` inside a correlated subquery!):
     - Call `Node *gen_expr = build_generation_expression(rel, var->varattno);`
     - Adjust `varno` and `varlevelsup` using PostgreSQL's `ChangeVarNodes(gen_expr, 1, var->varno, 0)` AND `IncrementVarSublevelsUp(gen_expr, var->varlevelsup, 0)` (check `rewriteManip.h` exact API!).
     -Wait: what if `gen_expr` is `NULL` (e.g. a virtual column whose default/expression is malformed or missing)? Reject cleanly with `UnsupportedQueryException`.
     - What if `gen_expr` contains a `COLLATE`, type coercion, or `SQLValueFunction` / non-immutable function? Recursively calling `BindExpression(gen_expr)` binds it using all standard YAAP expression rules (and rejects anything unsupported cleanly before plan registration)!
   - **Whole-row `Var` (`varattno == 0`)**: already rejected at line 600 (`varattno <= 0`), which stays safe.
   - **0 stored columns referenced (`SELECT virt_const FROM t_virt`)**:
     - If `virt_const` is `GENERATED ALWAYS AS (42) VIRTUAL` (references NO stored columns of `t_virt`), `remove_unused_columns` leaves `PhysicalTableScan::projected_columns` empty (`{}`)!
     - **CRITICAL CHECK**: Verify what `PhysicalSeqScan` does when `projected_columns.empty()` (e.g., `SELECT count(*) FROM t` or `SELECT 1 FROM t`)! Let's check `yaap_opt_translator_nodes_scan_agg.cpp` and `physical_seq_scan.cpp` for empty `projected_columns` — it already supports 0 projected columns for `SELECT count(*)` and `SELECT 1 FROM t`, and `ValidateTableScan` (`plan_capability_validator.cpp:722-730`) already validates `projected_columns.empty()`!
   - **Virtual column in `NOT NULL` / `CHECK` / `WHERE` / `GROUP BY` / `JOIN` / `ORDER BY` / `WINDOW`**:
     - Because substitution happens right inside `BindExpression(Var)`, every SQL clause receives the expanded expression transparently!
     - Verify `result->not_null` check (`query_binder.cpp:620-630`): no longer applicable to the virtual `Var` itself since we return the bound `gen_expr` directly.
   - **Check `rte` table permissions (`selectedCols`)**:
     - PG's parser already recorded BOTH the virtual column AND the underlying stored columns referenced by `gen_expr` (or PG checks `selectedCols` on `perminfo` inside `ExecCheckPermissions` — verify `ExecCheckPermissions` in `pg_yaap_start_optimizer_executor` passes for virtual columns!).

### Part B: `TEMP TABLE` (`RELPERSISTENCE_TEMP`)
1. **Leader-Only Enforcement**:
   - When ANY relation in the query (including inside subqueries, CTEs, or `EXISTS`) has `rel->rd_rel->relpersistence == RELPERSISTENCE_TEMP`, set `uses_temp_table_ = true` on `QueryBinder` (propagating up from child binders to root `QueryBinder`), and set `bundle->requires_leader_only = true` in `OptimizerPlanBundle` (`optimizer_registry.cpp`).
   - Verify `pipeline_leader.cpp:360-383`:
     - `const bool force_leader_only = state->requires_leader_only;`
     - `control->num_workers = force_leader_only ? 1 : bgworker_count;`
     - `const int target_bgworkers = force_leader_only ? 0 : ...;`
     -Wait: Look closely at `pipeline_leader.cpp:381-383` and lines 420–600! When `pg_yaap.leader_participation = false` (the default!) AND `force_leader_only = true`, does `PipelineLeader` STILL execute tasks on the leader when `target_bgworkers == 0`?
     - **MUST VERIFY THIS IN `pipeline_leader.cpp` BEFORE CODING!** Look at `pipeline_leader.cpp`: if `pg_yaap_leader_participation == false`, does `PipelineLeader` run tasks on the leader when `force_leader_only == true`, or does it require `leader_participation || force_leader_only`?! Let's read `pipeline_leader.cpp:420-620` right before implementing Item 12 (or right now)!
2. **Heap Scan / `ReadStream` on `TEMP TABLE`**:
   - Verify `physical_seq_scan.cpp` & `physical_seq_scan_read_stream.cpp`:
     - Does `read_stream_begin_relation` (`ReadStream`) work on `RELPERSISTENCE_TEMP` (`MAIN_FORKNUM`, `LocalBuffer`)? In PG 18, `read_stream_begin_relation` supports `RelationUsesLocalBuffers(rel)` (Wait: verify whether `pg_yaap`'s custom visibility / block range parallel scan `table_beginscan_parallel` or `table_beginscan` works on `RELPERSISTENCE_TEMP`! Remember `table_beginscan_parallel` is forbidden on temp tables in PG, whereas `PhysicalSeqScan` uses block-range `table_beginscan_bm` or `ReadBufferExtended` with `RBM_NORMAL`!). Must inspect `physical_seq_scan_read_stream.cpp` and `physical_seq_scan.cpp` carefully!
3. **`TEMP TABLE` created `ON COMMIT DELETE ROWS` / `DROP` / `TRUNCATE` / uncommitted inserts in same txn**:
   - Snapshot & local buffer visibility: leader's `queryDesc->snapshot` sees all uncommitted rows inserted by the current session in `LocalBuffer`!

---

## 3. Architecture & Layer-Boundary Design

- `src/core/` & `src/optimizer/`: Zero changes! Both features are purely host-binding (`src/postgres/`) and existing `requires_leader_only` runtime support (`src/executor/`).
- `src/postgres/binding/query_binder.hpp/.cpp` & `query_binder_expr.cpp`:
  - Record `(rtindex -> relid)` (or inspect `GetRte(var)->relid` directly during `BindExpression(Var)`) and expand `ATTRIBUTE_GENERATED_VIRTUAL` via `build_generation_expression` + `ChangeVarNodes`.
  - Allow `RELPERSISTENCE_TEMP`, record `uses_temp_table_ = true`, propagate to `bundle->requires_leader_only = true`.

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/binding/query_binder.hpp` & `.cpp`**
   - Add `bool uses_temp_table_ = false;` (plus `bool UsesTempTable() const noexcept { return *uses_temp_table_; }` shared pointer/flag across parent-child binders just like `referenced_relids_`!).
   - In `BindFromNode(RTE_RELATION)`:
     - Remove `rel->rd_rel->relpersistence == RELPERSISTENCE_TEMP` throw; instead set `*uses_temp_table_ = true;`.
     - Remove the `has_generated_virtual` throw (lines 2015-2038).
     - Note on `LogicalGet::output_names` / `output_types`: leave the virtual slot in `output_types` as `Invalid` (or its bound type) — `BindExpression(Var)` never creates a `BoundColumnRefExpression` pointing to the virtual slot anyway, so `remove_unused_columns` never includes the virtual column in `projected_columns`! Wait: check `PhysicalTableScan` / `ValidateTableScan` when `projected_columns` has NOT included the virtual slot vs `SELECT *`:
       - Wait: `ValidateTableScan` checks `scan.projected_columns` (if non-empty) or `scan.column_types` (if `projected_columns` is empty! Look at `plan_capability_validator.cpp:722-730` — let's check lines 710-735 of `plan_capability_validator.cpp`!). If `scan.projected_columns` is empty (e.g., `SELECT count(*) FROM t_virt` or `SELECT virt_const FROM t_virt`), `ValidateTableScan` might loop over `scan.column_types`! Must inspect lines 700-735 of `plan_capability_validator.cpp` and skip virtual columns (or ensure `SELECT virt_const` works even if the virtual column has type `Invalid` or valid type)!
2. **`src/postgres/binding/query_binder_expr.cpp` (`IsA(pg_expr, Var)`)**
   - When `rte != nullptr && rte->rtekind == RTE_RELATION && OidIsValid(rte->relid) && var->varattno > 0`:
     - Open relation (`RelationIdGetRelation(rte->relid)`), check `TupleDescAttr(desc, var->varattno - 1)`:
       - If `attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL`:
         - Call `Node *gen_expr = build_generation_expression(relation, var->varattno);`
         - Close `relation`.
         - If `gen_expr == nullptr`, throw `UnsupportedQueryException`.
         - `ChangeVarNodes(gen_expr, 1, var->varno, 0);`
         - If `var->varlevelsup > 0`, `IncrementVarSublevelsUp(gen_expr, var->varlevelsup, 0);`
         - `return BindExpression(gen_expr);`
       - Else read `result->not_null = attr->attnotnull;` as before.
   - Wait: what if `var->varattno` in a `VIRTUAL` column references a *partitioned* table or *dropped* column? `RTE_RELATION` ensures valid heap table, and `ChangeVarNodes` + `BindExpression` resolves each underlying stored `Var` cleanly.
   - Also check `query_binder.cpp:740-780` (`RegisterOutputBindings`): does `RegisterOutputBindings` try to look up `pg_bindings_` when a `Var` is expanded? No — `gen_expr` references the underlying stored `attno`s which ARE registered in `pg_bindings_`!
3. **`src/postgres/extension/optimizer_registry.cpp`**
   - After `binder.BindQuery(parse)`, if `binder.UsesTempTable()`, set `bundle->requires_leader_only = true;`.
4. **`src/executor/runtime/pipeline_leader.cpp` & `src/executor/operators/scan/physical_seq_scan*`** (inspect & fix if needed)
   - Verify `force_leader_only` runs all tasks on leader even when `pg_yaap.leader_participation = off`.
   - Verify `PhysicalSeqScan` + `ReadStream` handles `RelationUsesLocalBuffers(rel)` (`RELPERSISTENCE_TEMP`) without attempting shared-buffer / parallel-worker-incompatible calls.

---

## 5. Parallelism, Memory & Spill Considerations

- **`VIRTUAL` generated columns**: Fully parallel across all `bgworker`s! Underlying stored columns are projected once in `PhysicalSeqScan` (or LLVM-deformed!) and the generation expression runs vectorized in `PhysicalFilter` / `PhysicalProjection` / `PhysicalHashJoin`.
- **`TEMP TABLE`**: Enforces `requires_leader_only = true` (`target_bgworkers = 0`, `num_workers = 1`), completely isolating `LocalBuffer` reads to the owning leader backend process while still benefiting from vectorized execution, `DataChunk<2048>`, LLVM deform JIT, and spill/memory accounting!

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `CREATE TABLE t_virt (id int, a int, b numeric(10,2), c numeric(10,2) GENERATED ALWAYS AS (a * b + 1) VIRTUAL, s text GENERATED ALWAYS AS ('k_' || id::text) VIRTUAL, vc int GENERATED ALWAYS AS (42) VIRTUAL);`
  - `SELECT * FROM t_virt ORDER BY id;` (`expect_yaap=True`)
  - `SELECT vc FROM t_virt;` (only constant virtual col referenced! `expect_yaap=True`)
  - `SELECT id, c FROM t_virt WHERE c > 10 GROUP BY id, c ORDER BY id;` (`expect_yaap=True`)
  - `SELECT v1.id, (SELECT v2.c FROM t_virt v2 WHERE v2.id = v1.id) FROM t_virt v1;` (correlated subquery referencing virtual col, `expect_yaap=True`)
  - `SELECT l.id FROM t l WHERE EXISTS (SELECT 1 FROM t_virt v WHERE v.a = l.id AND v.c > 0);` (`expect_yaap=True`)
  - Virtual column wrapping a `VOLATILE` function (`random()`): verify cleanly falls back to PG (`expect_yaap=False`).
- `CREATE TEMP TABLE tmp_a (id int, grp int, val numeric(12,2), txt text);`
  - Test with BOTH `pg_yaap.parallel_max_workers = 4, pg_yaap.leader_participation = off` AND `leader_participation = on`:
  - Simple scan, filter, `HASH_GROUP_BY`, `JOIN` (temp × temp and temp × permanent table!), `WINDOW`, `ORDER BY`, `LIMIT`, `EXPLAIN ANALYZE` (`expect_yaap=True`).
  - Uncommitted `INSERT`/`DELETE`/`UPDATE` inside a transaction (`BEGIN; INSERT ...; DELETE ...; SELECT ...; ROLLBACK;`) verifying local-buffer MVCC visibility!
  - Tight memory spill test on temp table (`pg_yaap.memory_limit = '64MB'`).
