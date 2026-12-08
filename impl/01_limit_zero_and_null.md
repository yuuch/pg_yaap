# Item 01: Support `LIMIT 0`, `LIMIT NULL` / `LIMIT ALL`, and `OFFSET`-Only Queries

**Report Reference**: §3.2 (`LIMIT 0` rejected fallback)

---

## 1. Background & Fallback Site(s)

Currently `pg_yaap` overloads `limit_count == 0` as a sentinel meaning "no limit":
- `src/postgres/binding/plan_capability_validator.cpp:1049-1055`:
  - Rejects `lim.limit_count == nullptr` (`"LIMIT count is missing"`), which rejects `SELECT ... OFFSET k` without `LIMIT`.
  - Rejects `!TryParseLimitValue(lim.limit_count, cnt) || cnt == 0` (`"LIMIT count is not a positive constant"`), which rejects both `LIMIT 0` and `LIMIT NULL` / `LIMIT ALL`.
- `src/executor/translator/yaap_pipeline_init.cpp:252-259`:
  - Rejects `limit_count == 0`.
- `src/executor/runtime/pipeline_descriptor.hpp:646, 726`:
  - `OrderOpBody::limit_count` (`/* >0: emit at most limit_count rows (after offset) */`) and `LimitOpBody::limit_count` carry no `has_limit` boolean.
- `src/executor/operators/filter_proj/physical_limit.cpp:63`:
  - `const bool has_limit = (limit_count_ > 0);`
- `src/executor/operators/sort_window/physical_order.cpp:927, 1047, 1086`:
  - `global.limit_count > 0` guards limit enforcement and `WITH TIES` tie comparison.

As a result, `SELECT ... LIMIT 0`, `SELECT ... LIMIT NULL`, `SELECT ... LIMIT ALL`, and `SELECT ... OFFSET 5` all fall back to PostgreSQL.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **`LIMIT 0`** (with or without `OFFSET k`, with or without `ORDER BY`, with or without `WITH TIES`):
   - Always returns **0 rows** (`FETCH FIRST 0 ROWS WITH TIES` also returns 0 rows because there is no 0th/last emitted row to tie against).
   - Must still execute/validate side-effect-free query structure cleanly, respect permissions, and never pass `keep_rows == 0` to `PhysicalTopN` (whose binary max-heap requires `max_rows >= 1`).
2. **`LIMIT NULL` / `LIMIT ALL` (`Query::limitCount` is a NULL `Const` or `nullptr` when `limitOffset != nullptr`)**:
   - Equivalent to "no upper bound on row count"; if `OFFSET k` is present, skip the first `k` rows and emit all remaining rows.
   - Note: PG parser emits `limitCount = Const(INT8, isnull=true)` for `LIMIT NULL`, `limitCount = nullptr` for `LIMIT ALL` with `OFFSET`, and `limitCount = nullptr, limitOffset != nullptr` for `OFFSET k`.
3. **Negative `LIMIT` / `OFFSET` constants (e.g., `LIMIT -1`, `OFFSET -1`)**:
   - PostgreSQL evaluates these at runtime and raises `ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE` (`"LIMIT must not be negative"`) or `ERRCODE_INVALID_ROW_COUNT_IN_RESULT_OFFSET_CLAUSE` (`"OFFSET must not be negative"`).
   - Keeping negative constants rejected in `PlanCapabilityValidator` (`TryParseLimitValue` returns `false` on negative values) ensures PostgreSQL produces the exact runtime error without breaking non-negative plans.
4. **Overflow on `limit_count + limit_offset`**:
   - Guard against `uint64_t` overflow when computing `end_target = limit_offset + limit_count` (clamp to `UINT64_MAX`, and ensure `ORDER_BY + LIMIT` routing to `PhysicalTopN` only happens when `has_limit && limit_count > 0 && !with_ties && keep_rows_u64 <= 4096`).
5. **Nested subqueries / CTEs / `UNION ALL` branches**:
   - `(SELECT ... LIMIT 0)` or `(SELECT ... ORDER BY a LIMIT 0)` inside subqueries or `UNION ALL` branches must also short-circuit cleanly.

---

## 3. Architecture & Layer-Boundary Design

- `src/core/` & `src/optimizer/`: `LogicalLimit` and `PhysicalLimit` already store `Expression* limit_count` (`nullptr` allowed) and `Expression* limit_offset` (`nullptr` allowed). No PG dependency is introduced.
- `src/postgres/`: `PlanCapabilityValidator` uses `TryParseLimitValue` extended to distinguish:
  - `LIMIT NULL` (null `BoundConstantExpression` -> `has_limit = false`),
  - `limit_count == nullptr` (`OFFSET`-only -> `has_limit = false`),
  - positive or zero integer constant (`has_limit = true, limit_count = cnt`).
- `src/executor/`: `LimitOpBody` and `OrderOpBody` become explicit `(bool has_limit, uint64_t limit_count, uint64_t limit_offset)` POD structs in DSA.

---

## 4. Concrete File-by-File Code Changes

1. **`src/executor/runtime/pipeline_descriptor.hpp`**
   - In `OrderOpBody`: add `bool has_limit;` adjacent to `bool limit_with_ties;` (adjust `_pad0` or remove padding byte so struct stays compact POD).
   - In `LimitOpBody`: add `bool has_limit;` and `uint8_t _pad[7];` (explicit alignment).
2. **`src/executor/operators/filter_proj/physical_limit.hpp` & `.cpp`**
   - Add `bool has_limit_` field on `PhysicalLimit` (default `true`, initialized via constructor + `desc_->body.limit.has_limit`).
   - In `PhysicalLimit::ExecuteInPlace`:
     - Replace `const bool has_limit = (limit_count_ > 0);` with `const bool has_limit = (desc_ != nullptr ? desc_->body.limit.has_limit : has_limit_);`.
     - Early out immediately before `pg_atomic_fetch_add_u64` if `has_limit && limit_count_ == 0`:
       ```cpp
       if (has_limit && limit_count_ == 0) {
           chunk.reset_lightweight();
           return OperatorResultType::FINISHED;
       }
       ```
3. **`src/executor/operators/sort_window/physical_order.hpp` & `.cpp`**
   - Add `bool has_limit_` on `PhysicalOrder` and `bool has_limit = false` on `OrderGlobalSourceState`.
   - In `GetGlobalSourceState`: read `state->has_limit` from `has_limit_ || (desc_ != nullptr && desc_->body.order.has_limit)`.
   - In `GetData`:
     - If `global.has_limit && global.limit_count == 0`: set `local.done = true; local.sorter.reset(); return SourceResultType::FINISHED;` (do not emit rows).
     - Replace `global.limit_count > 0` in lines 1047 and 1086 with `global.has_limit`.
4. **`src/executor/runtime/pipeline_descriptor.cpp`**
   - Serialize & reconstruct `has_limit` for both `OpKind::ORDER` (`OrderOpBody`) and `OpKind::LIMIT` (`LimitOpBody`).
5. **`src/executor/translator/yaap_pipeline_init.cpp` & `yaap_opt_plan_printer.cpp`**
   - Replace `TryParseLimitExpression` usage with a helper `TryParseLimitSpec(const Expression *count_expr, bool &out_has_limit, uint64_t &out_count)`:
     - `count_expr == nullptr` -> `out_has_limit = false, out_count = 0, return true`.
     - If `count_expr` is (or casts directly around) a `BoundConstantExpression` with `IsNull()` -> `out_has_limit = false, out_count = 0, return true`.
     - Otherwise parse non-negative integer via `TryParseLimitExpression` -> `out_has_limit = true, out_count = val, return true`.
   - In `PhysicalOperatorType::LIMIT` translation:
     - When `IsTopNNode(op)`:
       - Only select `PipelineTopN` when `has_limit && limit_count > 0 && !limit.with_ties && keep_rows_u64 <= 4096`.
       - Otherwise use `PipelineOrder` passing `has_limit, limit_count, limit_offset, limit.with_ties` (including `LIMIT 0` or `OFFSET`-only `has_limit = false`).
     - When non-TopN `LIMIT`:
       - Build `PipelineLimit(has_limit, limit_count, limit_offset, shared_payload_dp)`.
   - Update `yaap_opt_plan_printer.cpp` (`IsTopNNode` / `OptimizerOpTypeName` / details) so `LIMIT 0` prints `ORDER_LIMIT` / `LIMIT` with `limit=0` instead of `TOP_N` (`keep_rows=0`), and `LIMIT NULL` prints `offset=...` / `limit=ALL`.
6. **`src/postgres/binding/plan_capability_validator.cpp`**
   - Update `TryParseLimitValue` (or add `TryParseLimitCountSpec`):
     - Accept `lim.limit_count == nullptr` when `lim.limit_offset != nullptr` (and even if both null as degenerate no-op).
     - Accept `BoundConstantExpression` with `IsNull()` (`LIMIT NULL`) as valid.
     - Accept `cnt == 0` (`LIMIT 0`).
     - Reject negative constants or non-constant expressions (e.g., column ref / volatile expr).

---

## 5. Parallelism, Memory & Spill Considerations

- **`LIMIT 0`**: `PhysicalLimit::ExecuteInPlace` returns `FINISHED` on the very first chunk; `task.cpp:189` detects `PhysicalOperatorType::LIMIT` returning `FINISHED` with no stateful downstream and propagates `sink_saturated = true`, short-circuiting all background workers without scanning the table.
- **`ORDER BY ... LIMIT 0`**: Setting `has_limit = true, limit_count = 0` on `PhysicalOrder` avoids calling `PhysicalTopN` (which allocates a `keep_rows` TDC and asserts `max_rows > 0`). As an optional fast path in `yaap_pipeline_init.cpp`, if `ORDER BY ... LIMIT 0` has `has_limit && limit_count == 0`, note that `PhysicalOrder` still needs to validate no runtime errors in input expressions only if PG does — PG actually skips scanning below `Limit(0)` via `ExecSetParamPlan`/early stop (`nodeLimit.c` pulls 0 tuples when `count == 0`!). Either routing to `PipelineOrder(has_limit=true, limit_count=0)` or skipping scan safely produces 0 rows. Routing to `PipelineLimit(has_limit=true, limit_count=0)` above `child` (without `PipelineOrder`) avoids sorting all rows only to discard 100% of them! Let's check: does PG evaluate `1/0` in `SELECT 1/x FROM t ORDER BY x LIMIT 0`? In PG, `Limit` evaluates `count=0` in `ExecLimit` -> `LIMIT_EMPTY` before pulling ANY tuple from `Sort`! Wait: `PhysicalOrder` pulls all tuples into sink BEFORE `GetData` sees `limit_count == 0` unless we avoid `PipelineOrder` for `limit_count == 0`! Dropping `PipelineOrder` (lowering `ORDER BY ... LIMIT 0` directly to `PipelineLimit(has_limit=true, limit_count=0)` over `order.children[0]`, or setting `sink_saturated` immediately) both avoids an O(N log N) sort AND matches PG's zero-tuple pull behavior!
- **`OFFSET`-only (`has_limit = false`)**: All `bgworker` tasks share `LimitSharedPayload::claimed_rows` atomically via `pg_atomic_fetch_add_u64` and never hit `end_target` (never set `FINISHED` prematurely).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT id, v FROM t LIMIT 0;` (`expect_yaap=True`, 1 & 4 workers)
- `SELECT id, v FROM t LIMIT 0 OFFSET 5;` (`expect_yaap=True`)
- `SELECT id, v FROM t ORDER BY id LIMIT 0;` (`expect_yaap=True`)
- `SELECT id, v FROM t ORDER BY v FETCH FIRST 0 ROWS WITH TIES;` (`expect_yaap=True`)
- `SELECT id, v FROM t ORDER BY id LIMIT NULL;` (`expect_yaap=True`)
- `SELECT id, v FROM t ORDER BY id LIMIT ALL OFFSET 3;` (`expect_yaap=True`)
- `SELECT id, v FROM t ORDER BY id OFFSET 3;` (`expect_yaap=True`)
- `SELECT id, v FROM t OFFSET 100000;` (offset larger than table, returns 0 rows, `expect_yaap=True`)
- `SELECT * FROM (SELECT id FROM t ORDER BY id LIMIT 0) s UNION ALL SELECT id FROM t WHERE id <= 2;` (`expect_yaap=True`)
- Negative test: `SELECT id FROM t LIMIT -1;` (remains rejected to PG and raises PG's standard negative-limit error).
