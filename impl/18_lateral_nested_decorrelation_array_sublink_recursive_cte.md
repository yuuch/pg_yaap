# Item 18: `LATERAL` Subqueries, Cross-Level Nested Decorrelation, `ARRAY(SELECT ...)`, and `WITH RECURSIVE` CTEs

**Report Reference**: §4.4 (`LATERAL` subqueries, cross-level nested decorrelation, `ARRAY_SUBLINK`, `WITH RECURSIVE` CTE)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder.cpp:2599-2600`:
  `if (rte->lateral) throw yaap::UnsupportedQueryException("Unsupported query shape: LATERAL RTE");`
- `src/postgres/binding/query_binder.cpp:2098-2099`:
  `if (rte->self_reference) throw yaap::UnsupportedQueryException("Unsupported recursive CTE");`
- `src/postgres/binding/query_binder_expr.cpp:1518-1520`:
  `if (sublink->subLinkType == ARRAY_SUBLINK || sublink->subLinkType == CTE_SUBLINK) throw ...;`
- `src/optimizer/planner/decorrelate_dependent_join.cpp` & `src/executor/translator/yaap_pipeline_init.cpp`:
  Nested multi-level `LEFT_DELIM_JOIN` / `DELIM_SCAN` outer-delim column propagation still has edge-case gaps where outer `delim` columns do not flow cleanly through inner `DELIM_JOIN`s.

---

## 2. PostgreSQL Semantics & Edge Cases

### Part A: `LATERAL` Subqueries (`RTE_SUBQUERY` with `rte->lateral == true`)
1. **Forms of `LATERAL` in PG**:
   - Implicit comma join: `FROM t, LATERAL (SELECT ... WHERE u.k = t.k) s` (`JoinExpr` / `FromExpr` list!).
   - Explicit join: `FROM t LEFT JOIN LATERAL (SELECT ... WHERE u.k = t.k LIMIT 3) s ON true`.
   - **Important distinction**:
     - `JOIN LATERAL` produces **0..N** rows per outer row (unlike `EXPR_SUBLINK` which is `JOIN_SINGLE` `0..1` row)!
     - `CROSS JOIN LATERAL` / `, LATERAL`: `LogicalDependentJoin(JOIN_INNER)`!
     - `LEFT JOIN LATERAL (...) ON cond`: `LogicalDependentJoin(JOIN_LEFT)` with `cond` attached!
     - `LATERAL` combined with `RTE_FUNCTION` / `VALUES`: `RTE_FUNCTION` stays on PG (§6.3); `LATERAL (VALUES (...))` can be supported if `VALUES` supports correlated `Var`s (by lowering 1-row `VALUES` over `LogicalDelimGet`).
2. **Binding outer-level `Var`s inside `LATERAL` (`varlevelsup == 0` vs `varlevelsup == 1`!)**:
   - **CRITICAL PG DETAIL**: Inside PG's `Query` for a `LATERAL` `RTE_SUBQUERY`, references to preceding sibling RTEs in the parent `FROM` clause have **`varlevelsup == 1`** (pointing to the parent `Query`'s `rtable`)!
   - Wait: Look at `QueryBinder::GetRte(::Var *var)`! Because `QueryBinder` for the `RTE_SUBQUERY` sets `parent_ = this`, `varlevelsup == 1` walks up to `parent_`, where all *preceding* FROM items have already been bound and registered in `parent_->pg_bindings_`!
   - **Order of binding in `BindFromExprList` & `BindFromNode(JoinExpr)`**:
     - Left child MUST be bound *before* right child (already true at `query_binder.cpp:1936, 2154`!).
     - After binding `left_child`, `left_child`'s RTE output bindings are ALREADY registered in `this->pg_bindings_`!
     - When `right_child` (`RTE_SUBQUERY` with `rte->lateral == true`) contains correlated references into `left_child`:
       - Compute `correlated_columns = CollectCorrelatedColumnsFromPlan(right_child.get(), left_tables);`
       - If `!correlated_columns.empty()`: emit `LogicalDependentJoin(join_type)` (with `dependent = true, perform_delim = true`) instead of `LogicalCrossProduct` / `LogicalComparisonJoin`!
       - **Pitfall (`LEFT JOIN LATERAL` with `LIMIT` or `ORDER BY` inside `LATERAL`)**: When `DecorrelateDependentJoin` pushes `DELIM_GET` down into `right_child`, `LIMIT` / `TOP-N` inside a correlated subquery MUST become per-delim-key partitioned `ROW_NUMBER() OVER (PARTITION BY delim_cols ...)` <= `limit` (NOT global `LIMIT`), matching DuckDB's `DecorrelateDependentJoin`! Verify whether `decorrelate_dependent_join.cpp` already rewrites `LOGICAL_LIMIT` inside dependent joins; if not, implement per-delim-group `ROW_NUMBER()` rewrite or reject `LIMIT` inside `LATERAL` cleanly until wired!

### Part B: Cross-Level Nested Decorrelation
- Fix multi-level `LogicalDelimJoin` -> `LogicalDelimJoin` chains where an inner subquery references columns from BOTH the immediate parent and a grandparent outer query:
  - Ensure `CollectCorrelatedColumnsFromPlan` only captures bindings belonging to `left_tables` at the current join level, while deeper grandparent references bubble up cleanly through the intermediate `DelimGet` / `DelimJoin` (adding grandparent correlated columns to the intermediate `DelimJoin::correlated_columns` AND output projections so `DELIM_SCAN` at level 2 receives both level 0 and level 1 keys!).
  - In `yaap_pipeline_init.cpp` (`yaap_opt_translator_nodes_join.cpp`): ensure `delim_outer_child` / `delim_outer_bindings` propagation works when `delim_outer_child` itself sits above or inside an outer `DelimJoin`!

### Part C: `ARRAY(SELECT ...)` (`ARRAY_SUBLINK`)
- Bind `ARRAY_SUBLINK`:
  - Subquery produces 1 column `c`.
  - If correlated: add `ARRAY_AGG(c)` grouped by `correlated_columns` (using Item 15's `ARRAY_AGG`!) and `LEFT JOIN` onto the outer plan, replacing NULL (0 rows from subquery) with empty array `'{}'` via `COALESCE(arr, '{}')`!
  - If uncorrelated: evaluate scalar `ARRAY_AGG(c)` (1 row) + `COALESCE(..., '{}')`!

### Part D: `WITH RECURSIVE` CTEs
- PG represents `WITH RECURSIVE cte(cols) AS (non_recursive_term UNION [ALL] recursive_term)` as a `CommonTableExpr` with `cterecursive = true` whose `ctequery` is a `SetOperationStmt` (`SETOP_UNION`) with `rarg` containing a `RangeTblRef` (`rte->rtekind == RTE_CTE && rte->self_reference == true`)!
- **Execution Architecture (`PhysicalRecursiveCTE`)**:
  - `LogicalRecursiveCTE` (`table_index`, `union_all`, children `[non_recursive_plan, recursive_plan]`) + `LogicalCTEScan(cte_table_index)`.
  - `PhysicalRecursiveCTE` in `src/executor/`:
    1. Run `non_recursive` pipeline -> populate `working_table` (`TupleDataCollection`) + `output_table` (if `!union_all`, deduplicate via `HashTable`!).
    2. Loop while `working_table.row_count > 0`:
       - Feed `working_table` as the source for `PhysicalCTEScan` inside `recursive` pipeline!
       - Sink `recursive` pipeline output into `next_working_table` (if `!union_all`, probe & insert into seen `HashTable` so already-seen rows are excluded!).
       - Append `next_working_table` to `output_table` and swap `working_table = next_working_table`!
    3. Emit `output_table` to downstream consumers!
  - Notice: each iteration runs existing `MetaPipeline` tasks cleanly, controlled by the leader loop in `TaskScheduler` / `PipelineLeader`! (Requires cycle-iteration support in `MetaPipeline` / `Event` scheduler, keeping `seen` hash table + `working_table` in DSA!).

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Enhance `decorrelate_dependent_join.cpp` for `LATERAL` `JOIN_INNER`/`JOIN_LEFT` (`DependentJoin` with `LIMIT` -> `ROW_NUMBER()` rewrite!) and cross-level correlated propagation.
  - Add `LogicalRecursiveCTE` & `PhysicalRecursiveCTE` (`src/optimizer/logical_operator.hpp`, `physical_plan.hpp`).
- `src/postgres/`:
  - `query_binder.cpp`: allow `rte->lateral` on `RTE_SUBQUERY`, wire `LogicalDependentJoin` in `BindFromExprList` & `BindFromNode(JoinExpr)` when right side has correlated refs to left; bind `ARRAY_SUBLINK` via `ARRAY_AGG` + `COALESCE('{}')`; bind `WITH RECURSIVE` CTE (`cterecursive` + `self_reference`).
- `src/executor/`:
  - Implement `PhysicalRecursiveCTE` + iterative pipeline execution in `TaskScheduler` / `PipelineLeader`.

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/binding/query_binder.cpp` & `src/optimizer/planner/decorrelate_dependent_join.cpp`**
   - Remove `rte->lateral` throw at line 2599 (keep rejecting `rte->lateral` on `RTE_FUNCTION` via existing `RTE_FUNCTION` check!).
   - In `BindFromExprList` and `BindFromNode(JoinExpr)`: detect correlated references in `right_child` pointing to `left_child` tables and construct `LogicalDependentJoin(join_type)`.
   - Fix `DecorrelateDependentJoin` for `JOIN_INNER` / `JOIN_LEFT` dependent joins (including pushing `DELIM_GET` past `LIMIT`/`ORDER BY` by rewriting `LIMIT k` to `ROW_NUMBER() OVER (PARTITION BY delim_keys ORDER BY ...) <= k`) and multi-level nested `DelimJoin` binding propagation.
2. **`src/postgres/binding/query_binder_expr.cpp` & `query_binder.cpp` (`ARRAY_SUBLINK`)**
   - Bind `ARRAY_SUBLINK` subquery, wrap with `ARRAY_AGG` + `COALESCE(..., '{}')`, promote via `JOIN_SINGLE` / `LEFT` outer join.
3. **`src/optimizer/` + `src/executor/operators/cte/` + `src/executor/runtime/` (`WITH RECURSIVE`)**
   - Add `LogicalRecursiveCTE`, `PhysicalRecursiveCTE`, `OpKind::RECURSIVE_CTE`, iterative working-table / seen-hash-table loop in `PipelineLeader` / `TaskScheduler` + `PhysicalCTEScan` swap per round.
4. **`src/postgres/binding/plan_capability_validator.cpp`**
   - Validate `RECURSIVE_CTE` (types, hashability if `!union_all`), `LATERAL` `JOIN_INNER`/`JOIN_LEFT` without unsupported shapes.

---

## 5. Parallelism, Memory & Spill Considerations

- `LATERAL` decorrelates into standard parallel `HashJoin` + `DelimScan`, running fully parallel across all workers.
- `WITH RECURSIVE`: each iteration runs parallel scan/join/agg tasks over `working_table`; `seen` hash table (`!union_all`) lives in DSA and tracks memory against `RuntimeAcquireExternalBytes` (`memory_limit`). Include an explicit `CHECK_FOR_INTERRUPTS()` + cancel check per recursion round so infinite recursive CTEs respect `statement_timeout` and `Ctrl-C` (`SIGINT`) cleanly!

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT t.id, s.top_val FROM t, LATERAL (SELECT u.val AS top_val FROM u WHERE u.k = t.id ORDER BY u.val DESC LIMIT 2) s ORDER BY t.id, s.top_val;` (`expect_yaap=True`)
- `SELECT t.id, s.v FROM t LEFT JOIN LATERAL (SELECT u.v FROM u WHERE u.k = t.id) s ON true ORDER BY t.id, s.v;` (`expect_yaap=True`, testing 0 matches -> NULL preservation!)
- 3-level cross-level correlated subquery (`level 0 -> level 1 -> level 2` referencing level 0 AND level 1 columns, `expect_yaap=True`).
- `SELECT t.id, ARRAY(SELECT u.v FROM u WHERE u.k = t.id ORDER BY u.id) FROM t ORDER BY t.id;` (including empty result `'{}'`, NULL elements, `expect_yaap=True`).
- `WITH RECURSIVE tree AS (SELECT id, parent_id, 0 AS depth FROM nodes WHERE parent_id IS NULL UNION ALL SELECT n.id, n.parent_id, t.depth + 1 FROM nodes n JOIN tree t ON n.parent_id = t.id) SELECT * FROM tree ORDER BY depth, id;` (`UNION ALL` and `UNION` cycle termination on a cyclic graph! `expect_yaap=True`).
- Cycle infinite-loop test with `statement_timeout = '1s'` -> cleanly cancels without hanging workers!
- Across `workers=(1, 4)`.
