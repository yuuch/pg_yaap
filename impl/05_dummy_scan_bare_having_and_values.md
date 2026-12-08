# Item 05: `PhysicalDummyScan` & `PhysicalValuesScan` (Bare `HAVING`, `FROM`-less `SELECT`, `VALUES (...)`)

**Report Reference**: §3.4 (Bare `HAVING` without aggregates or `GROUP BY`) + §4.7d (`VALUES (...)` and `FROM`-less scalar `SELECT`)

---

## 1. Background & Fallback Site(s)

- `src/optimizer/logical_operator.hpp:30`: `LogicalOperatorType::LOGICAL_DUMMY` enum value exists, but no `LogicalDummyScan` class, `PhysicalDummyScan` node, or executor operator exists.
- `src/postgres/binding/query_binder_agg_window.cpp:561-574`:
  - Rejects `SELECT ... FROM t WHERE ... HAVING ...` when there are no aggregates and no `GROUP BY`.
- `src/postgres/binding/query_binder.cpp:2618-2620`:
  - Rejects `fromlist == nullptr || list_length(fromlist) == 0` (`SELECT 1 + 2`, `SELECT (SELECT count(*) FROM t)`).
- `src/postgres/binding/query_binder.cpp:2148`:
  - Rejects `rte->rtekind == RTE_VALUES` (`SELECT * FROM (VALUES (1, 'a'), (2, 'b')) AS v(id, name)`).

---

## 2. PostgreSQL Semantics & Edge Cases

1. **`FROM`-less `SELECT` (`SELECT 1, 'a'`, `SELECT 1 WHERE false`, `SELECT (SELECT max(a) FROM t)`)**:
   - Behaves as a single 0-column input row passed through `WHERE` -> `Projection` -> `Distinct` -> `Order` -> `Limit`.
   - `WHERE false` returns 0 rows; `WHERE true` returns 1 row.
   - `SELECT COUNT(*)` with no `FROM` returns 1 row (`1`), and `SELECT SUM(1) WHERE false` returns 1 row (`NULL`).
2. **Bare `HAVING` (`SELECT 1 FROM t WHERE 1/a = 1 HAVING cond`)**:
   - PostgreSQL treats `HAVING` without `GROUP BY` as a single implicit group even when there are 0 aggregates.
   - Crucially, PostgreSQL **does not scan `t` or evaluate `WHERE` at all** (unless a subquery or aggregate exists, Wait — in PG `SELECT 1 FROM t WHERE 1/0 = 1 HAVING true` does NOT scan `t` and does NOT raise division by zero! Why? Wait: let's verify in `psql` whether PG evaluates `WHERE` or drops the FROM scan completely when there are no aggregates and no GROUP BY and `HAVING` is present! Actually `query_binder_agg_window.cpp:565` explicitly tested and documented: `SELECT 1 FROM t WHERE 1/a = 1 HAVING true returns one row`).
   -Wait: what if `pg_query->targetList` or `pg_query->havingQual` references a column of `t`? PG rejects ungrouped column refs at parse/analysis time (`column must appear in the GROUP BY clause or be used in an aggregate function`), so in a valid bare-`HAVING` query, `targetList` and `havingQual` contain NO `Var`s referencing `t` (only constants, outer correlated vars, or subqueries!).
   - Still keep `RecordReferencedRelid` on `t` (done in `BindQuery` at line 2602) so permission checks (`PlannedStmt->permInfos`) and cache invalidation still apply!
3. **`VALUES (...)` (`RTE_VALUES`)**:
   - `rte->values_lists` is a `List` of `List` of `Node *` (one inner list per row).
   - `rte->coltypes`, `rte->coltypmods`, `rte->colcollations` give the coerced target column types (set by PG parser across all rows of the `VALUES` construct!).
   - **Edge cases**:
     - Each cell expression can be a `Const` OR an arbitrary scalar expression (`1 + 2`, `'abc'::text`, `NULL`, `CURRENT_DATE`, `DECIMAL` with differing scale from `coltypmod` -> cast via `CastOrAdoptType`!).
     - What if a cell in `VALUES` references a correlated/LATERAL column or subquery (e.g. `VALUES ((SELECT count(*) FROM t))`)? If `VALUES` contains a `Var` (`LATERAL`) or `SubLink`, either promote/reject cleanly: for pure non-table expressions (`ExprCompiler` evaluates on dummy 1-row chunk on leader!), subqueries inside `VALUES` can be rejected cleanly in binder unless promoted (or evaluated per row). Specifically: allow arbitrary constant/scalar expressions (no `Var`, no `SubLink`) first; reject `VALUES` with `Var`/`SubLink` cleanly until Item 18 (`LATERAL`).
     - Empty `VALUES`? PG syntax disallows 0-row `VALUES`.
     - Zero-column `VALUES`? PG disallows empty `VALUES ()`.
     - `VALUES` with `N` rows: column types must match `rte->coltypes`/`coltypmods`/`colcollations`, and `DECIMAL` values (including special `NaN`/`±Infinity`!) must update `decimal_special::Seen()`.

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Add `LogicalDummyScan` (reusing `LogicalOperatorType::LOGICAL_DUMMY`) and `LogicalValues` (`LogicalOperatorType::LOGICAL_VALUES`) in `src/optimizer/logical_operator.hpp`.
  - Add `PhysicalDummyScan` (`PhysicalOperatorType::DUMMY_SCAN`) and `PhysicalValuesScan` (`PhysicalOperatorType::VALUES_SCAN`) in `src/optimizer/physical/physical_plan.hpp` and `physical_plan_generator.cpp`.
  - Update optimizer rules (`filter_pushdown.cpp`, `remove_unused_columns.cpp`, `predicate_propagation.cpp`, `common_subplan_elimination.cpp`, `join_order_relation_manager.cpp`, `planner_normalizer.cpp`, `decorrelate_dependent_join.cpp`) to treat `LOGICAL_DUMMY` / `LOGICAL_VALUES` as 0-child leaf relations (preserving `table_index` and output columns).
- `src/executor/`:
  - New source operators `PhysicalDummyScan` and `PhysicalValuesScan` in `src/executor/operators/scan/physical_dummy_scan.{hpp,cpp}` (registered in `meson.build`, `pipeline_descriptor.hpp/.cpp`, `yaap_pipeline_init.cpp`, `yaap_opt_plan_printer.cpp`).
  - `PhysicalDummyScan`: emits 1 chunk with `count = 1` (0 columns) once across all workers via `pg_atomic_exchange_u32(&shared->emitted, 1)`.
  - `PhysicalValuesScan`: during leader translation (`yaap_pipeline_init.cpp`), evaluates each row's expressions via `ExprExecutor` (on a 1-row dummy `DataChunk`) into a DSA `TupleDataCollection` (`ValuesSharedPayload`) using the same `TupleDataLayout` + `Gather` path used by `PhysicalOrder` / `Materialize`! Workers read slices of `M` rows atomically via `pg_atomic_fetch_add_u32(&shared->next_row, chunk_cap)` and `Gather` into output `PipelineChunk`s!
  - Why leader-evaluated `TupleDataCollection` for `VALUES`?
    1. Zero runtime expression-per-row overhead inside worker loops.
    2. Automatically handles `VALUES` of 1 row or 10,000 rows in parallel across workers (`GetData` pulls 2048 rows at a time from DSA `TupleDataCollection`).
    3. Reuses battle-tested `TupleDataCollection` + `Gather` + `StringRef` heap storage (handles `VARCHAR`, `BPCHAR`, `INT128`, `DECIMAL` specials, `NULL` bitmaps uniformly!).

---

## 4. Concrete File-by-File Code Changes

1. **`src/optimizer/logical_operator.hpp`**
   - Add `LOGICAL_VALUES` to `LogicalOperatorType`.
   - Define `LogicalDummyScan` (`TableIndex table_index`, `estimated_cardinality = 1`).
   - Define `LogicalValues`:
     ```cpp
     class LogicalValues : public LogicalOperator {
     public:
         TableIndex table_index;
         std::vector<std::string> output_names;
         std::vector<ColumnTypeInfo> output_types;
         std::vector<std::vector<std::unique_ptr<Expression>>> rows;
         explicit LogicalValues(TableIndex table_index)
             : LogicalOperator(LogicalOperatorType::LOGICAL_VALUES), table_index(table_index) {}
     };
     ```
2. **Optimizer rules & planner (`src/optimizer/`)**
   - `physical_plan.hpp` & `physical_plan_generator.cpp`: add `PhysicalOperatorType::DUMMY_SCAN` (`PhysicalDummyScan`) and `PhysicalOperatorType::VALUES_SCAN` (`PhysicalValuesScan`, holding cloned/owned `Expression*` rows + `column_types` + `projected_columns`).
   - `remove_unused_columns.cpp`: preserve `PhysicalDummyScan`/`LogicalDummyScan` (`table_index`), prune unused columns from `LogicalValues` (`projected_columns`) or keep `column_types` intact.
   - `filter_pushdown.cpp`, `predicate_propagation.cpp`, `join_order_relation_manager.cpp`, `planner_normalizer.cpp`, `decorrelate_dependent_join.cpp`, `common_subplan_elimination.cpp`: handle `LOGICAL_DUMMY` and `LOGICAL_VALUES` cleanly as leaf nodes (`estimated_cardinality` 1 and `rows.size()` respectively).
3. **`src/executor/runtime/pipeline_descriptor.hpp` & `.cpp`**
   - Add `OpKind::DUMMY_SCAN` (`DummyScanOpBody{dsa_pointer shared_payload;}`) and `OpKind::VALUES_SCAN` (`ValuesScanOpBody{dsa_pointer output_schema; dsa_pointer layout; dsa_pointer tdc; dsa_pointer shared_payload;}`).
4. **`src/executor/operators/scan/physical_dummy_scan.hpp` & `.cpp` & `meson.build`**
   - Implement `PhysicalDummyScan` (1 empty row, atomic claim) and `PhysicalValuesScan` (atomic row cursor over DSA `TupleDataCollection`, refreshing `decimal_special::Seen()` if any wide/64-bit decimal row has a special value!).
5. **`src/executor/translator/yaap_pipeline_init.cpp` & `yaap_opt_plan_printer.cpp`**
   - Translate `DUMMY_SCAN` -> `PipelineDummyScan`.
   - Translate `VALUES_SCAN` -> evaluate each row using `ExprCompiler` + `ExprExecutor` on a single-row dummy `EvalBatch` (preserving `ExprEvalHostCtx` & `decimal_special::Seen()`), append into DSA `TupleDataCollection` with `TupleDataLayout` matching `output_schema`, wrap in `PipelineValuesScan`.
6. **`src/postgres/binding/query_binder.cpp` & `query_binder_agg_window.cpp` & `plan_capability_validator.cpp`**
   - `query_binder.cpp`:
     - When `fromlist == nullptr || list_length(fromlist) == 0`: build `LogicalDummyScan`!
     - In `BindFromNode` (`RTE_VALUES`): bind `rte->values_lists`, coerce each cell with `CastOrAdoptType(cell, col_lt, type_registry_)`, reject cleanly if any cell contains `BOUND_SUBQUERY` or `BOUND_COLUMN_REF` (`LATERAL`).
   - `query_binder_agg_window.cpp` (`BindAggregate`):
     - When `!pg_query->hasAggs && pg_query->groupClause == nullptr && pg_query->groupingSets == nullptr && pg_query->havingQual != nullptr`:
       - Replace `input` with `std::make_unique<yaap::LogicalDummyScan>(GenerateTableIndex())` (returning that as the input to `BindHaving`!).
   - `plan_capability_validator.cpp`:
     - Validate `DUMMY_SCAN` (0 children) and `VALUES_SCAN` (0 children, validate each expression and each output column type `IsPassThroughSafe()`).

---

## 5. Parallelism, Memory & Spill Considerations

- **`PhysicalDummyScan`**: Only 1 worker gets the single row (`pg_atomic_exchange_u32 == 0`), all other workers immediately return `SourceResultType::FINISHED`. Works with `parallel_max_workers = 1..12` and `leader_participation = on/off`.
- **`PhysicalValuesScan`**: Reads from DSA `TupleDataCollection` (`Gather`) in parallel chunks across workers; respects `DecimalMayHaveSpecial` by setting `chunk.set_decimal_may_have_special(...)` or calling `decimal_special::MarkSeen()` during leader materialization if any special NUMERIC was produced!
- **Large `VALUES` (e.g., 100k rows)**: Check `DSA` allocation sizing in `TupleDataCollectionAllocate` / `BuildValuesTdc` so `heap_capacity` fits all string bytes without fixed overflow (resize or precompute total string bytes across the constant rows before allocating!).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT 1, 'hello'::text, 3.14;` (`expect_yaap=True`)
- `SELECT 1 + 2 WHERE false;` (`expect_yaap=True`)
- `SELECT (SELECT count(*) FROM t);` (`expect_yaap=True`)
- `SELECT 1 FROM t WHERE 1/0 = 1 HAVING true;` (must return 1 row without div-by-zero! `expect_yaap=True`)
- `SELECT 1 FROM t HAVING false;` (`expect_yaap=True`, 0 rows)
- `SELECT 1 FROM t WHERE 1/0 = 1 HAVING EXISTS (SELECT 1 FROM t WHERE id = 1);` (`expect_yaap=True`, 1 row)
- `SELECT * FROM (VALUES (1, 'a', 1.5), (2, NULL, 2.75), (3, 'c', 'NaN'::numeric)) AS v(id, s, n) ORDER BY id;` (`expect_yaap=True`)
- `SELECT v.id, t.val FROM (VALUES (1), (2), (99)) AS v(id) LEFT JOIN t ON v.id = t.id ORDER BY v.id;` (`expect_yaap=True`)
- `SELECT * FROM (VALUES (1 + 2, upper('ab'))) AS v(a, b);` (`expect_yaap=True`)
- Across `workers=(1, 4)` and `jit_deform=(True, False)`.
