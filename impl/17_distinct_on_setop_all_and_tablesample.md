# Item 17: `DISTINCT ON`, `INTERSECT ALL` / `EXCEPT ALL`, and `TABLESAMPLE`

**Report Reference**: §4.7 (`DISTINCT ON`, `INTERSECT ALL` / `EXCEPT ALL`, `TABLESAMPLE`)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder.cpp:2483-2484`:
  `if (pg_query->hasDistinctOn) throw yaap::UnsupportedQueryException("DISTINCT ON is not supported");`
- `src/postgres/binding/query_binder.cpp:2196-2197`:
  `if ((setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT) && setop_stmt->all) throw yaap::UnsupportedQueryException("Unsupported query shape: INTERSECT ALL / EXCEPT ALL");`
- `src/postgres/binding/query_binder.cpp:2597-2598`:
  `if (rte->tablesample != nullptr) throw yaap::UnsupportedQueryException("Unsupported query shape: TABLESAMPLE clause");`

---

## 2. PostgreSQL Semantics & Edge Cases

### Part A: `DISTINCT ON (k1, k2, ...) ... ORDER BY k1, k2, extra DESC`
1. **PG rule**: The `DISTINCT ON` expressions MUST match the leftmost prefix of `ORDER BY` (PG parser checks this).
2. **Lowering Strategy (`ROW_NUMBER() = 1` vs `FIRST`)**:
   - Rewrite cleanly in `QueryBinder::BindDistinct` (or right before `BindOrder`/`BindProjection`!):
     - Compute `distinct_on` key expressions ($k_1, \dots, k_m$) and any `ORDER BY` expressions ($o_1, \dots, o_r$) over `input`.
     - If `pg_query->sortClause` has orderings beyond (or including) the `DISTINCT ON` keys:
       - Build a `LogicalWindow` with `partitions = {k_1, ..., k_m}`, `orders = remaining_or_all_sort_clauses`, `window_func = ROW_NUMBER()`, and `rank_limit = 1` (triggering `PhysicalWindow`'s existing `use_local_topk` partition Top-1 pruning optimization!).
       - Followed by `LogicalFilter(row_number = 1)`.
       - **Important**: If the outer query ALSO has `ORDER BY k1, k2, ...` (`pg_query->sortClause != nullptr`), `BindOrder` still orders the surviving 1-per-group rows (Wait: when `pg_query->sortClause` is empty, i.e. `SELECT DISTINCT ON (k1) k1, val FROM t` with NO `ORDER BY`, PG takes an arbitrary row per `k1` — `ROW_NUMBER() OVER (PARTITION BY k1)` with `rank_limit = 1` is valid and deterministic per run!).
     - **Pitfall (`NULL`s in `DISTINCT ON` keys & `BPCHAR` trailing spaces)**:
       - `PhysicalWindow` partition hashing already treats `NULL = NULL` and trims `BPCHAR` trailing spaces (Bug 30!), matching PG `DISTINCT ON`!
     - **Pitfall (Outer query `LIMIT` / `SELECT` expressions)**:
       - Remember PG `DISTINCT ON` evaluates `targetList` expressions conceptually alongside `DISTINCT ON` (so `SELECT DISTINCT ON (a) a, b + 1` or `SELECT DISTINCT ON (a) a, b ORDER BY a, c DESC` where `c` is `resjunk` in `targetList`!): `BindProjection` must project the `DISTINCT ON` columns (excluding `row_number` and `resjunk` `ORDER BY` columns after `BindOrder`!).

### Part B: `INTERSECT ALL` & `EXCEPT ALL`
1. **Multiset SQL Semantics**:
   - Let $L$ have multiplicity $c_L(r)$ for distinct row $r$, and $R$ have multiplicity $c_R(r)$ (with `NULL`s equal to `NULL`s and `BPCHAR` trailing-space-trimmed!).
   - **`L INTERSECT ALL R`**: emit $r$ exactly $\min(c_L(r), c_R(r))$ times!
   - **`L EXCEPT ALL R`**: emit $r$ exactly $\max(c_L(r) - c_R(r), 0)$ times!
2. **DuckDB-style Parallel Vectorized Lowering (using existing operators + 1 tiny `PhysicalRepeat` / `Unnest` or `PhysicalHashJoin` mode!)**:
   - Actually, look how clean `EXCEPT ALL` / `INTERSECT ALL` can be implemented in `yaap_opt_translator` or via a small multiplicity-aware `PhysicalHashJoin` / `HashAgg + Repeat`:
     - Wait: compare **Option 1 (`HashAgg COUNT(*)` + `HashJoin` + `ExpandCount` operator)** vs **Option 2 (Per-row sequence numbering via `ROW_NUMBER() OVER (PARTITION BY all_cols)` + regular `SEMI`/`ANTI` `HashJoin` on `(all_cols, rn)`!)**:
       - Look at Option 2 for **`EXCEPT ALL` & `INTERSECT ALL`**:
         - Left side: `ROW_NUMBER() OVER (PARTITION BY col_1, ..., col_k)` -> `(row, rn)`!
         - Right side: `ROW_NUMBER() OVER (PARTITION BY col_1, ..., col_k)` -> `(row, rn)`!
         - Wait: `INTERSECT ALL` = `SEMI JOIN` on `(col_1, ..., col_k, rn)` (with `NULL = NULL`, i.e., `null_keys_match = true`)!
         - `EXCEPT ALL` = `ANTI JOIN` on `(col_1, ..., col_k, rn)` (`null_keys_match = true`)!
       - **WAIT**: Think about Option 1 (`HashAgg` + `PhysicalRepeatRows`) vs Option 2 (`Window ROW_NUMBER` + `HashJoin`):
         - Option 1 is MUCH faster and uses far less memory when duplicates are high (e.g. `EXCEPT ALL` on millions of identical rows only stores 1 group entry + count instead of materializing every row inside `PhysicalWindow`!), AND only needs one tiny 80-line `PhysicalRepeat` (or `MultiplicityJoin` mode) in `src/executor/`!
         - Let's design Option 1 cleanly:
           1. Aggregate $L$ by all columns `(c_1..c_k) -> cnt_L = COUNT(*)`.
           2. Aggregate $R$ by all columns `(c_1..c_k) -> cnt_R = COUNT(*)`.
           3. `HashJoin` (`null_keys_match = true`):
              - `INTERSECT ALL`: `INNER JOIN` outputting `(c_1..c_k, LEAST(cnt_L, cnt_R))`.
              - `EXCEPT ALL`: `LEFT JOIN` outputting `(c_1..c_k, GREATEST(cnt_L - COALESCE(cnt_R, 0), 0))`, filtered to `emit_cnt > 0`.
           4. A tiny pipeline operator `PhysicalExpandRows` (`emit_cnt_slot`): for each input row `r` with count `k`, emits `k` copies of `r` into output chunks (`2048` rows at a time, preserving `HAVE_MORE_OUTPUT` state across chunks so `k = 1,000,000` never overflows 2048-row chunks!)!
         - That's completely parallel, handles spilling cleanly via existing `HashAgg` + `HashJoin`, and handles arbitrary duplicate counts!

### Part C: `TABLESAMPLE SYSTEM(pct) [REPEATABLE(seed)]` & `BERNOULLI(pct)`
1. **PG `TableSampleClause`**:
   - Built-in PG methods: `SYSTEM` (`TSM_SYSTEM`, OID lookup by name `"system"`) and `BERNOULLI` (`TSM_BERNOULLI`, OID `"bernoulli"`). (Custom `tsm_*` methods like `tsm_system_rows` stay on PG cleanly).
   - `pct` in `[0, 100]` (`float4`/`float8` constant or simple expr — if `< 0` or `> 100` or `NaN` or `NULL`, let PG raise `ERRCODE_INVALID_TABLESAMPLE_ARGUMENT`).
   - `REPEATABLE(seed)`: deterministic seed (`uint32_t`)!
2. **Execution in `PhysicalSeqScan`**:
   - `SYSTEM(pct)`: per-block PRNG hash `(seed, blockno)` decides whether to scan or skip each Heap block! (In `PhysicalSeqScan`, skip block in `ReadStream` / morsel loop if `!BlockSampleSelected(seed, blockno, pct)`!).
   - `BERNOULLI(pct)`: scan blocks normally; after deform, filter active rows in chunk with fast PRNG / `(seed, blockno, offset_number)` so `REPEATABLE(seed)` is deterministic even across `1` vs `4` workers!!
   - **Notice that**: hashing `(seed, ItemPointer(blockno, offnum))` makes `REPEATABLE(seed)` **100% deterministic regardless of worker count or morsel scheduling order**! (Even matches repeatable sampling across runs!).

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Extend `SetOperationType` with `INTERSECT_ALL`, `EXCEPT_ALL` (or `all = true` on `INTERSECT`/`EXCEPT` in `LogicalSetOperation` / `PhysicalSetOperation` + `LogicalRepeat` / `PhysicalRepeat` OR expand directly in `LogicalPlanner::Normalize` / `PhysicalPlanGenerator`).
  - Add `SampleMethod` (`NONE`, `SYSTEM`, `BERNOULLI`), `double sample_percent`, `bool has_repeat_seed`, `uint32_t repeat_seed` on `LogicalGet` & `PhysicalTableScan`.
- `src/postgres/`:
  - `query_binder.cpp`:
    - Implement `DISTINCT ON` lowering inside `BindDistinct` / `BindProjection` / `BindOrder`.
    - Allow `SETOP_INTERSECT` / `SETOP_EXCEPT` with `all = true` (coercing branch types via existing `BindSetOperation` common-type logic!).
    - Bind built-in `TABLESAMPLE SYSTEM` / `BERNOULLI` (`const` pct in `[0, 100]` and optional `REPEATABLE` const seed) into `LogicalGet`.
- `src/executor/`:
  - `PhysicalExpandRows` (or `PhysicalRepeat`) in `src/executor/operators/filter_proj/` for `INTERSECT ALL` / `EXCEPT ALL`.
  - Block/tuple sampling inside `PhysicalSeqScan` (`SeqScanOpBody`: `sample_mode`, `sample_percent`, `has_repeat_seed`, `repeat_seed`).

---

## 4. Concrete File-by-File Code Changes

1. **Part A (`DISTINCT ON`)**:
   - `src/postgres/binding/query_binder.cpp`:
     - In `BindQuery` / `BindDistinct` / `BindProjection`: when `pg_query->hasDistinctOn` is true:
       - Extract `distinctClause` sort-group refs (partition keys) and `sortClause` (order keys).
       - Build `LogicalWindow` (`ROW_NUMBER()`, `rank_limit = 1`), `LogicalFilter(rn = 1)`, then `LogicalProjection` projecting non-junk `targetList` (plus any outer `ORDER BY` if `sortClause` differs or preserve `ORDER BY` via `BindOrder`!).
       - Note on `ORDER BY` after `DISTINCT ON`: `BindOrder` runs above `LogicalFilter(rn = 1)` so final output order respects `pg_query->sortClause`!
2. **Part B (`INTERSECT ALL` / `EXCEPT ALL`)**:
   - `src/optimizer/logical_operator.hpp`, `src/optimizer/physical/physical_plan.hpp`: support `INTERSECT` / `EXCEPT` with `all = true` (`SetOperationType`), and lower in `yaap_pipeline_init.cpp` (or `PhysicalPlanGenerator`) to `HashAgg(COUNT(*))` on both branches + `HashJoin(null_keys_match=true)` + `PhysicalExpandRows`.
   - `src/executor/operators/filter_proj/physical_expand_rows.{hpp,cpp}` + `OpKind::EXPAND_ROWS` in `pipeline_descriptor.{hpp,cpp}` + `PlanCapabilityValidator` (`SET_OPERATION`).
3. **Part C (`TABLESAMPLE`)**:
   - `src/optimizer/logical_operator.hpp` (`TableSampleSpec`), `physical_plan.hpp` (`PhysicalTableScan::tablesample`).
   - `src/postgres/binding/query_binder.cpp` & `plan_capability_validator.cpp`.
   - `src/executor/runtime/pipeline_descriptor.hpp`, `yaap_opt_translator_nodes_scan_agg.cpp`, `physical_seq_scan.cpp`, `physical_seq_scan_read_stream.cpp`.

---

## 5. Parallelism, Memory & Spill Considerations

- `DISTINCT ON`: uses `PhysicalWindow`'s `use_local_topk` (`rank_limit = 1`) — workers prune per-partition rows locally to 1 row during sink, cutting memory and spill dramatically!
- `INTERSECT ALL` / `EXCEPT ALL`: fully parallel via `HashAgg` + `HashJoin` + stateless chunk-splitting `PhysicalExpandRows`.
- `TABLESAMPLE`: stateless per-block / per-tuple hash check using `(seed, blockno, offnum)` — runs at full scan speed across all parallel workers, deterministic when `REPEATABLE(seed)` is specified.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT DISTINCT ON (grp) grp, id, val FROM t ORDER BY grp, val DESC, id;` (with NULLs in `grp`, `BPCHAR` trailing spaces, `LIMIT`, inside subquery, `expect_yaap=True`).
- `SELECT DISTINCT ON (grp) grp, val FROM t;` (without `ORDER BY` -> verify cardinality & group keys match `pg_yaap.enabled = off`, `expect_yaap=True`).
- `(SELECT a, b FROM l UNION ALL SELECT a, b FROM l) INTERSECT ALL (SELECT a, b FROM r)` (including NULLs, 0-multiplicity, `BPCHAR` trailing spaces, empty branch, `expect_yaap=True`).
- `l EXCEPT ALL r` (multiplicity `3 - 1 = 2`, `1 - 3 = 0`, NULLs, `expect_yaap=True`).
- `SELECT COUNT(*), SUM(id) FROM big_t TABLESAMPLE SYSTEM(50) REPEATABLE(42);` (`expect_yaap=True`, compare across `workers=(1, 4)` and reasonable count range vs `pg_yaap.enabled=off` — note PRNG differs from PG's sampler unless `REPEATABLE` checks self-consistency across worker counts & row validity; verify `TABLESAMPLE SYSTEM(0)` -> 0 rows, `SYSTEM(100)` -> all rows, `BERNOULLI(0)` -> 0 rows, `BERNOULLI(100)` -> all rows exact parity!).
