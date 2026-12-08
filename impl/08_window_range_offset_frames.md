# Item 08: Full `RANGE` Window Frames (Forward & Value/Interval Offsets)

**Report Reference**: §3.7 (`RANGE` window frames currently restricted to `UNBOUNDED PRECEDING .. CURRENT ROW / UNBOUNDED FOLLOWING`)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/plan_capability_validator.cpp:1018-1034`:
  - Only allows `RANGE` frames for `SUM/COUNT/AVG/MIN/MAX` when:
    - `UNBOUNDED_PRECEDING .. CURRENT_ROW / UNBOUNDED_FOLLOWING`, OR
    - `w.orders.empty() && CURRENT_ROW .. UNBOUNDED_FOLLOWING`.
  - Rejects `RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING` with `ORDER BY`, `RANGE BETWEEN 10 PRECEDING AND 5 FOLLOWING`, `RANGE BETWEEN INTERVAL '1 day' PRECEDING AND CURRENT ROW`, `RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING`, etc.
- `src/postgres/binding/query_binder_agg_window.cpp:1318-1363`:
  - Only extracts integer offsets via `ExtractFrameOffsetConst` (rejects `DECIMAL`, `FLOAT8`, `INTERVAL` offsets).
- `src/executor/operators/sort_window/physical_window.cpp:1050-1250`:
  - Running fast path assumes `UNBOUNDED PRECEDING .. CURRENT ROW` or full partition; general sliding path (`lines 1252-1282`) assumes `ROWS` mode (`wf.frame_mode == ROWS`).

---

## 2. PostgreSQL Semantics & Edge Cases

1. **`RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING` (with `ORDER BY`)**:
   - Includes all rows from the **start of the current row's peer group** through `run_end - 1`.
   - E.g. if rows have keys `[10, 20, 20, 30]`, for both rows with `20`, the frame is `[1, 4)` (`20, 20, 30`).
2. **`RANGE` with `OFFSET PRECEDING` / `OFFSET FOLLOWING`**:
   - PostgreSQL requires a single `ORDER BY` expression when value offsets are used (enforced by PG parser).
   - **NULL handling**:
     - Rows with `NULL` order key ONLY match other `NULL` order-key rows (`CURRENT ROW`, `OFFSET PRECEDING`, `OFFSET FOLLOWING` all include the entire `NULL` peer group `[null_lo, null_hi)`!).
     - A `NULL` order-key row is NEVER included in a non-NULL row's finite-offset frame, and vice versa! (Only `UNBOUNDED PRECEDING` / `UNBOUNDED FOLLOWING` cross between NULLs and non-NULLs: e.g. `RANGE BETWEEN UNBOUNDED PRECEDING AND 5 FOLLOWING` with `NULLS FIRST` includes NULLs; with `NULLS LAST` for a non-NULL row it stops before NULLs, and for a NULL row it includes the whole partition up to `run_end`!).
   - **`ASC` vs `DESC` direction**:
     - For `ASC`: `cur - start_off` (`PRECEDING`) / `cur + start_off` (`FOLLOWING`) for start, `cur - end_off` (`PRECEDING`) / `cur + end_off` (`FOLLOWING`) for end.
     - For `DESC`: "preceding" rows have **larger** values (`cur + offset`) and "following" rows have **smaller** values (`cur - offset`)!
   - **Negative or NULL offset**:
     - In PostgreSQL, negative (`-5 PRECEDING`) or `NULL` constant offset raises `ERRCODE_INVALID_PRECEDING_OR_FOLLOWING_SIZE` (`"frame start/end offset must not be negative"` / `"frame offset must not be null"`).
   - **Non-negative arithmetic & type rules (`in_range` functions in PG `utils/adt/`)**:
     - `INT2`/`INT4`/`INT8` with integral offset (`int2/4/8`): widen to `__int128` (`sub_off` / `add_off`) so `INT64_MIN`/`INT64_MAX` never overflows UB!
     - `DECIMAL` with `DECIMAL` (or integral cast to `DECIMAL`): align scales to `max(key_scale, off_scale)` using `NumericWideInt` (`__int128`). If key is `±Infinity` or `NaN`:
       - PG `in_range_numeric_numeric` semantics:
         - `NaN` only matches `NaN` (unless `offset == Infinity`? Actually in PG `numeric`, `NaN` is greater than `+Infinity`, and `NaN - finite = NaN`, so finite offset around `NaN` only matches `NaN`, and `±Infinity ± finite = ±Infinity`!). Check exact PG `in_range_numeric_numeric` behavior in `psql` during implementation!
     - `FLOAT4` / `FLOAT8` with `FLOAT8` offset:
       - Handle `NaN`, `+Infinity`, `-Infinity` per PG `in_range_float8_float8` (`NaN` matches `NaN`; `+Inf - finite = +Inf`; `sub = -Inf` when finite `- +Inf`, etc.).
     - `DATE` + `INT4` offset: `date_val ± offset_days` (in `int64_t` days, handling PG `DATE_IS_NOBEGIN`/`NOEND`!).
     - `DATE` / `TIMESTAMP` / `TIMESTAMPTZ` / `TIME` + `INTERVAL` offset:
       - PG `Interval` has `{TimeOffset time; int32 day; int32 month;}` (16 bytes).
       - Can reuse PG's exact `in_range_*` or `timestamp_pl_interval` / `timestamptz_pl_interval` / `time_pl_interval` / `date_pl_interval` via a lightweight host bridge helper (`PgEdgeCodec::CompareWindowRangeBound` or `WindowAddInterval`!), OR direct PG `Datum` comparison in `src/postgres/`! Wait: calling `PgEdgeCodec::InRangeInterval(...)` on the boundary pointer checks (only $O(N)$ boundary advances!) avoids reimplementing calendar/DST/timezone leap-month arithmetic AND guarantees 100% PG DST/timezone/leap-year parity!
   - **Non-constant column/expression offset** (e.g. `RANGE BETWEEN col_off PRECEDING AND ...`):
     - If PG allows variable offsets in `RANGE`, keep non-constant `startOffset`/`endOffset` rejected cleanly in `BindWindow` unless constant (Report §3.7 specifically targets `RANGE` frame offsets & forward `CURRENT ROW .. UNBOUNDED FOLLOWING`, while dynamic column-level offsets can also be mentioned/supported later or flagged clearly).

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Extend `WindowExprNode` (`logical_operator.hpp`) and `PhysicalWindowExpr` (`physical_plan.hpp`) to carry typed frame offset descriptors (instead of just `int64_t start_offset`/`end_offset`):
    ```cpp
    enum class WindowRangeOffsetKind : uint8_t {
        NONE = 0,
        INT64 = 1,
        DECIMAL_WIDE = 2,
        FLOAT64 = 3,
        INTERVAL = 4,
    };
    struct WindowRangeOffset {
        WindowRangeOffsetKind kind = WindowRangeOffsetKind::NONE;
        bool is_null_or_negative = false;
        int64_t i64_val = 0;
        core::NumericWideInt wide_val = 0;
        int8_t decimal_scale = 0;
        double f64_val = 0.0;
        uint8_t interval_bytes[16]{}; /* raw PG Interval POD */
    };
    ```
    All fields are PG-free POD (`interval_bytes[16]` keeps `src/optimizer/` and `src/core/` 100% PG-free!).
- `src/postgres/`:
  - `query_binder_agg_window.cpp`: bind `startOffset` and `endOffset` into `WindowRangeOffset` (supporting `INT2/4/8`, `DECIMAL`, `FLOAT4/8`, `INTERVAL`).
  - `pg_edge_codec.hpp/.cpp`: add `InRangeDateTimestampInterval(...)` helper calling PG `in_range_timestamp_interval` / `in_range_timestamptz_interval` / `in_range_date_interval` / `in_range_time_interval` (handles DST, calendar months, `±infinity` natively!).
  - `plan_capability_validator.cpp`: allow `RANGE` frames for `SUM/COUNT/AVG/MIN/MAX` across all `frame_start`/`frame_end` combinations whenever:
    - Either bounds are `UNBOUNDED_PRECEDING` / `CURRENT_ROW` / `UNBOUNDED_FOLLOWING`, OR
    - `w.orders.size() == 1` and the offset kind matches the order key type (`INT64` for integral/`DATE`, `DECIMAL_WIDE` for `DECIMAL`, `FLOAT64` for `FLOAT4/8`, `INTERVAL` for `DATE`/`TIMESTAMP`/`TIMESTAMPTZ`/`TIME`) and `!is_null_or_negative`!
- `src/executor/`:
  - Embed `WindowRangeOffset start_range_offset, end_range_offset;` + `Oid order_key_type_oid;` + `int8_t order_key_scale;` in `WindowFuncDesc` (`pipeline_descriptor.hpp`, POD!).
  - Implement $O(N)$ two-pointer sliding `RANGE` frame evaluation in `physical_window.cpp`.

---

## 4. Concrete File-by-File Code Changes

1. **`src/optimizer/logical_operator.hpp` & `src/optimizer/physical/physical_plan.hpp` & `physical_plan_generator.cpp`**
   - Define `WindowRangeOffsetKind` & `WindowRangeOffset` and add `start_range_offset` / `end_range_offset` to `WindowExprNode` and `PhysicalWindowExpr`.
2. **`src/postgres/binding/query_binder_agg_window.cpp`**
   - Extend `ExtractFrameOffsetConst` (plus a `ExtractRangeOffsetConst` helper for `RANGE` mode):
     - Evaluate/bind constant `startOffset` / `endOffset` nodes (`Const`, simple `RelabelType`/`FuncExpr` cast, unary minus -> detect negative!).
     - Populate `WindowRangeOffset` (`INT64`, `DECIMAL_WIDE`, `FLOAT64`, or 16-byte `INTERVAL`).
     - If `is_null_or_negative` or non-constant: reject cleanly in binder/validator so PG raises its standard `frame offset must not be negative/null` error!
3. **`src/postgres/types/pg_edge_codec.hpp` & `.cpp`**
   - Add `static bool WindowKeyInRangeInterval(Oid key_type_oid, int64_t key_val, int64_t cur_val, const uint8_t interval_bytes[16], bool sub, bool less);` calling PG's `DirectFunctionCall5(in_range_timestamp_interval / in_range_timestamptz_interval / in_range_date_interval / in_range_time_interval, ...)`.
4. **`src/executor/runtime/pipeline_descriptor.hpp` & `yaap_opt_translator_nodes_scan_agg.cpp`**
   - Store `WindowRangeOffset start_range_offset, end_range_offset;`, `Oid order_key_type_oid;`, `int8_t order_key_scale;` in `WindowFuncDesc`.
   - In `TranslateWindowNode`: populate `order_key_type_oid` and `order_key_scale` from `order_key_descs[0]` schema (`effective_schema[order_key_descs[0].col_idx]`).
5. **`src/executor/operators/sort_window/physical_window.cpp`**
   - Implement `EvaluateGeneralRangeFrame`:
     - **Case 1 (`UNBOUNDED_PRECEDING` .. `UNBOUNDED_FOLLOWING`, or `n_order_keys == 0`)**: whole partition `[run_start, run_end)`.
     - **Case 2 (`CURRENT_ROW` .. `UNBOUNDED_FOLLOWING`)**: walk peer groups `[pg, pg_end)`, evaluate `[pg, run_end - 1]` for every row in `[pg, pg_end)` (or use suffix accumulation if commutative; simple `eval_range(pg, run_end - 1, k)` or incremental suffix scan!).
     - **Case 3 (General `RANGE` with offset or `OFFSET_PRECEDING`/`OFFSET_FOLLOWING`)**:
       - Two monotonic pointers `lo = run_start`, `hi = run_start`:
         - For each `i` in `run_start .. run_end - 1`:
           - Determine `row_in_start_bound(rows[k], rows[i])` and `row_in_end_bound(rows[k], rows[i])` using PG's `in_range` semantics (handling `NULL` keys, `ASC`/`DESC`, `NULLS FIRST`/`LAST`, `OFFSET_PRECEDING`/`OFFSET_FOLLOWING`/`CURRENT_ROW`/`UNBOUNDED_*`).
           - Wait: check **monotonicity carefully** when NULLs exist! If `ORDER BY x NULLS FIRST` and `RANGE BETWEEN 5 PRECEDING AND 5 FOLLOWING`: NULL rows are at `[run_start, null_end)`, and for non-NULL rows `lo` jumps over NULLs cleanly; for `ORDER BY x NULLS LAST`, NULL rows are at `[null_start, run_end)` and for NULL rows `lo` advances to `null_start` and `hi` advances to `run_end`. In ALL cases (`NULLS FIRST` or `NULLS LAST`), both `lo` and `hi` move strictly monotonically forward across `run_start .. run_end`!
           - Verify `OFFSET_FOLLOWING .. OFFSET_FOLLOWING` (e.g. `RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING`) and `OFFSET_PRECEDING .. OFFSET_PRECEDING` (e.g. `RANGE BETWEEN 10 PRECEDING AND 5 PRECEDING`): both `lo` and `hi` still move strictly monotonically forward!
           - Call `eval_range(lo, hi - 1, i)` (with `lo >= hi` producing empty frame -> `0` for `COUNT`, `NULL` for `SUM/AVG/MIN/MAX`).
   - Note: `ROW_NUMBER` / `RANK` / `DENSE_RANK` / `LAG` / `LEAD` ignore frames per SQL standard.
6. **`src/postgres/binding/plan_capability_validator.cpp`**
   - Update `ValidateNode(WINDOW)` lines 1018-1034 to allow all supported `RANGE` bounds and validated offset kinds (`INT64`, `DECIMAL_WIDE`, `FLOAT64`, `INTERVAL`) matching `w.orders[0]`'s type!

---

## 5. Parallelism, Memory & Spill Considerations

- Each partition is evaluated locally on one worker over sorted `local.rows`; no cross-worker state changes.
- Two-pointer sweep is $O(N)$ pointer advancement (`eval_range` is $O(N \cdot \text{avg\_frame\_width})$, matching existing `ROWS` sliding path, with optional sliding sum/count later if needed).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING` with `ORDER BY` (ASC/DESC, peer ties, NULLs).
- `RANGE BETWEEN 10 PRECEDING AND 5 FOLLOWING` on `INT4`, `INT8`, `NUMERIC(12,2)` (with `DECIMAL` and `INT` offsets, plus `NaN`/`±Inf`), `FLOAT8` (with `NaN`/`±Inf`/`-0.0`), `DATE` (`+ INT` and `+ INTERVAL`).
- `RANGE BETWEEN INTERVAL '1 day' PRECEDING AND INTERVAL '2 hours' FOLLOWING` on `TIMESTAMP` and `TIMESTAMPTZ` (across DST boundary!) and `TIME`.
- `RANGE BETWEEN 10 PRECEDING AND 5 PRECEDING` and `RANGE BETWEEN 5 FOLLOWING AND 10 FOLLOWING` (ASC and DESC).
- `NULLS FIRST` vs `NULLS LAST` with mixed NULLs and non-NULLs under `UNBOUNDED PRECEDING AND 5 FOLLOWING`, `5 PRECEDING AND UNBOUNDED FOLLOWING`, and `5 PRECEDING AND 5 FOLLOWING`.
- Combined with `FILTER (WHERE ...)`!
- Negative tests: negative offset (`RANGE -1 PRECEDING`) and NULL offset (`RANGE NULL::int PRECEDING`) preserve exact PG errors.
