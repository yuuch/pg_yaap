# Item 16: Complete Window Functions (`FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`) + `GROUPS` & `EXCLUDE`

**Report Reference**: §4.6 (Window function full set, `GROUPS` frames, `EXCLUDE` modes)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder_internal.hpp:88-107` (`IsExecutorSupportedWindowKind`):
  Rejects `FIRST_VALUE` and `LAST_VALUE` even though `WindowFunctionKind` (`logical_operator.hpp:202-203`) and `FunctionBinder::ClassifyWindow` (`function_binder.cpp:1253-1254`) already define them!
- `src/postgres/functions/function_binder.cpp:1240-1256`:
  `NTH_VALUE`, `NTILE`, `PERCENT_RANK`, `CUME_DIST` classify as `UNKNOWN`.
- `src/postgres/binding/query_binder_agg_window.cpp:1310-1315`:
  Rejects `FRAMEOPTION_GROUPS` (`"Unsupported window frame mode: GROUPS"`) and `FRAMEOPTION_EXCLUDE_*` (`"Unsupported window frame EXCLUDE clause"`).

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Value Window Functions**:
   - `FIRST_VALUE(expr)`: value of `expr` at the **first** row of the current frame (NOT skipping NULLs! In SQL/PG `FIRST_VALUE` returns NULL if the first row in the frame is NULL, and returns NULL if the frame is empty).
   - `LAST_VALUE(expr)`: value of `expr` at the **last** row of the current frame (note: default frame with `ORDER BY` is `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`, where `LAST_VALUE` equals the last peer of the current row!).
   - `NTH_VALUE(expr, n)`: value of `expr` at the **1-based** `n`-th row of the current frame (`n` may be a column/expression per row!). If `n <= 0` -> in PG `ERRCODE_INVALID_ARGUMENT_FOR_NTH_VALUE` (`"argument of nth_value must be greater than zero"`)! If `n` is `NULL` or `n > frame_size` -> returns `NULL`.
2. **Ranking / Distribution Window Functions** (always operate over the entire partition `[run_start, run_end)`, ignoring frame clause):
   - `NTILE(num_buckets)`: `num_buckets` is `int64` (`> 0`; if `<= 0`, raise PG `ERRCODE_INVALID_ARGUMENT_FOR_NTILE`; if `NULL`, return `NULL`). Partition of size $N$ split into $B$ buckets: first $N \bmod B$ buckets have $\lfloor N/B \rfloor + 1$ rows, remaining have $\lfloor N/B \rfloor$ rows (return type `INT4`, 1-based).
   - `PERCENT_RANK()`: `(rank - 1) / (N - 1)` as `FLOAT8`; returns `0.0` when $N == 1$!
   - `CUME_DIST()`: `(peer_group_end - run_start) / N` as `FLOAT8` (fraction of partition rows $\le$ current row in `ORDER BY` order).
3. **`GROUPS` Frame Mode**:
   - Partition `[run_start, run_end)` is first partitioned into peer groups $G_0, G_1, \dots, G_{m-1}$ using `SameOrderKeys` (already computed in `physical_window.cpp`!).
   - `GROUPS` offsets count peer groups: `UNBOUNDED PRECEDING`, `N PRECEDING`, `CURRENT ROW`, `N FOLLOWING`, `UNBOUNDED FOLLOWING`.
   - Start of frame = `G_{lo}.start`, End of frame = `G_{hi}.end - 1` (clamped cleanly to `[0, m-1]`; empty if `lo > hi`).
   - Negative or NULL `N` raises `ERRCODE_INVALID_PRECEDING_OR_FOLLOWING_SIZE`.
4. **`EXCLUDE` Clause** (applies to `ROWS`, `RANGE`, and `GROUPS` frames for `SUM`/`COUNT`/`AVG`/`MIN`/`MAX`/`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`):
   - `EXCLUDE NO OTHERS` (default): exclude nothing.
   - `EXCLUDE CURRENT ROW`: exclude row index `i` from the frame (if `i` was inside `[lo, hi]`).
   - `EXCLUDE GROUP`: exclude all rows in current row `i`'s peer group `[pg_start(i), pg_end(i))`.
   - `EXCLUDE TIES`: exclude all rows in current row `i`'s peer group EXCEPT row `i` itself (`[pg_start(i), i)` and `(i, pg_end(i))` excluded, `i` kept if inside frame!).
   - **Pitfall (`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE` + `EXCLUDE`)**: Exclusion removes rows from the frame *before* picking the 1st / last / nth element (so `FIRST_VALUE` with `EXCLUDE CURRENT ROW` on a 1-row frame returns `NULL`, and `FIRST_VALUE` on row 0 of a 2-row frame `[0, 1]` returns row 1!).

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Extend `WindowFunctionKind` with `NTH_VALUE`, `NTILE`, `PERCENT_RANK`, `CUME_DIST`.
  - Extend `WindowFrameMode` with `GROUPS`.
  - Add `enum class WindowFrameExclude : uint8_t { NO_OTHERS = 0, CURRENT_ROW = 1, GROUP = 2, TIES = 3 };` on `WindowExprNode` and `PhysicalWindowExpr`.
- `src/postgres/`:
  - `function_binder.cpp`: classify `nth_value`, `ntile`, `percent_rank`, `cume_dist`.
  - `query_binder_internal.hpp` & `query_binder_agg_window.cpp` & `query_binder_expr.cpp`: enable all 6 window functions, `FRAMEOPTION_GROUPS`, and `FRAMEOPTION_EXCLUDE_*`; validate return types (`INT4` for `NTILE`, `FLOAT8` for `PERCENT_RANK`/`CUME_DIST`, `args[0]->return_type` for `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`).
  - `plan_capability_validator.cpp`: allow `GROUPS`, `EXCLUDE`, and all new `WindowFunctionKind`s (validate `args` expressions and return types).
- `src/executor/`:
  - `pipeline_descriptor.hpp`: extend `WindowFuncDesc` / `WindowFrameModeDesc` (`GROUPS`), add `WindowFrameExcludeDesc`, `arg2_col_idx` (for `NTH_VALUE` `n` / `NTILE` bucket count — supports both constant and per-row expression!).
  - `physical_window.cpp`: precompute `peer_group_bounds` once per partition when any window function uses `GROUPS` or `EXCLUDE GROUP`/`TIES` or `CUME_DIST`; evaluate frame bounds `[lo, hi]` with exclusion predicate `[ex_lo, ex_hi)` + `exclude_ties` cleanly in `EvaluateWindowFuncOnRun`!

---

## 4. Concrete File-by-File Code Changes

1. **`src/optimizer/logical_operator.hpp`, `physical_plan.hpp`, `physical_plan_generator.cpp`**
   - Add `WindowFunctionKind::{NTH_VALUE, NTILE, PERCENT_RANK, CUME_DIST}`, `WindowFrameMode::GROUPS`, `WindowFrameExclude`.
2. **`src/postgres/functions/function_binder.cpp`, `query_binder_internal.hpp`, `query_binder_agg_window.cpp`, `query_binder_expr.cpp`, `plan_capability_validator.cpp`**
   - Bind `nth_value`, `ntile`, `percent_rank`, `cume_dist`, `GROUPS`, and `EXCLUDE`.
   - Note `NTILE` output type is `INT4` (`LogicalType::Integer()`), `PERCENT_RANK`/`CUME_DIST` are `FLOAT8` (`LogicalType::Double()`).
3. **`src/executor/runtime/pipeline_descriptor.hpp` & `yaap_opt_translator_nodes_scan_agg.cpp`**
   - Update `WindowFuncKind`, `WindowFrameModeDesc`, `WindowFrameExcludeDesc`, and `arg2_col_idx` (`UINT16_MAX` if unused) in `WindowFuncDesc`.
   - Note in `TranslateWindowNode`: `NTILE` maps output `ColumnSchema` to `Integer` (`INT32`), `PERCENT_RANK`/`CUME_DIST` to `Double` (`FLOAT64`), `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE` inherit `args[0]` schema!
4. **`src/executor/operators/sort_window/physical_window.cpp`**
   - Add `EvaluateDistributionFuncs` (`NTILE`, `PERCENT_RANK`, `CUME_DIST`).
   - Add unified frame resolver producing active row ranges (handling `ROWS`, `RANGE`, `GROUPS`, and `EXCLUDE CURRENT ROW / GROUP / TIES`) for both aggregate window funcs (`SUM`/`COUNT`/`AVG`/`MIN`/`MAX`) AND frame-aware value funcs (`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`)!
   - Guard `NTH_VALUE` `n <= 0` and `NTILE` `b <= 0` with exact PG `ERRCODE_INVALID_ARGUMENT_FOR_*`.

---

## 5. Parallelism, Memory & Spill Considerations

- All computation operates on the partition-local `local.rows` slice after sorting; zero cross-worker contention and identical spill behavior.
- Precomputing peer-group start/end vector per partition is $O(N)$ memory and shared across all `WindowFuncDesc`s in that `PhysicalWindow`.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE(x, 2)`, `NTH_VALUE(x, 100)`, `NTH_VALUE(x, col_n)` across `ROWS`, `RANGE`, and `GROUPS` frames (`expect_yaap=True`).
- `NTILE(3)` (even & uneven partition sizes, `partition_size < 3`), `PERCENT_RANK()`, `CUME_DIST()` (including 1-row partitions and tied peers, `expect_yaap=True`).
- `GROUPS BETWEEN 1 PRECEDING AND 1 FOLLOWING` (with peers & NULLs, ASC/DESC, `expect_yaap=True`).
- `EXCLUDE CURRENT ROW`, `EXCLUDE GROUP`, `EXCLUDE TIES`, `EXCLUDE NO OTHERS` across `SUM`, `COUNT`, `FIRST_VALUE`, `LAST_VALUE`, `NTH_VALUE` (`expect_yaap=True`).
- Negative error tests: `NTH_VALUE(x, 0)` and `NTILE(0)` match PG error codes!
- Across `workers=(1, 4)`.
