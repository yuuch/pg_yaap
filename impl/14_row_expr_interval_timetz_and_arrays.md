# Item 14: `RowExpr`/`RowCompareExpr`, `INTERVAL`/`TIMETZ` Hash/Order, and Non-Constant Arrays

**Report Reference**: §4.3.3 (`RowExpr`/`RowCompareExpr`/row `IS NULL`) + §4.3.4 (`INTERVAL`/`TIMETZ` hash/order) + §4.3.5 (Non-constant arrays & `= ANY(array_col)`)

---

## 1. Background & Fallback Site(s)

1. **`RowExpr` / `RowCompareExpr` / `NullTest(argisrow=true)`**:
   - `src/postgres/binding/query_binder_expr.cpp:1100`: `if (test->argisrow) throw ...("Unsupported row-level NullTest");`
   - `src/postgres/binding/query_binder_expr.cpp:1593`: `T_RowExpr` and `T_RowCompareExpr` throw `"Unsupported expression node tag"`.
   - Causes `(a, b) = (1, 2)`, `(a, b) > (c, d)`, `ROW(a, b) IS NOT NULL`, `(a, b) IN (SELECT x, y FROM ...)` to fall back to PG.
2. **`INTERVAL` / `TIMETZ` Hash Equality & Ordering**:
   - `src/postgres/types/type_binder.cpp:92, 95`:
     `TIMETZOID -> LogicalType::Timetz(kCapPassThroughSafe)`
     `INTERVALOID -> LogicalType::Interval(kCapPassThroughSafe)`
   - Missing `kCapByteHashEq` / ordering support blocks `GROUP BY interval_col`, `DISTINCT timetz_col`, `HashJoin` on `interval`/`timetz`, `ORDER BY interval_col`, and `MIN`/`MAX(interval)`.
3. **Non-constant `ArrayExpr` & `x = ANY(array_col)`**:
   - `src/postgres/binding/query_binder_expr.cpp:1021, 1166`: rejects `ScalarArrayOpExpr` when RHS is a column/expression instead of constant array, and rejects `ArrayExpr` with non-constant elements; `TypeBinder` doesn't bind PG array OIDs (`INT4ARRAYOID`, `TEXTARRAYOID`, etc.) as native vector types.

---

## 2. PostgreSQL Semantics & Edge Cases

### Part A: `RowExpr`, `RowCompareExpr`, Row `NullTest`
1. **`RowCompareExpr` (`(a1, a2, ...) op (b1, b2, ...)` where `op` is `<, <=, >, >=, =, <>`)**:
   - Lexicographical comparison with SQL 3-valued NULL logic!
   - Example `(a1, a2) < (b1, b2)`:
     ```sql
     CASE
       WHEN a1 < b1 THEN true
       WHEN a1 > b1 THEN false
       WHEN a1 = b1 THEN (a2 < b2)
       ELSE NULL
     END
     ```
     (Crucial: in SQL, `(1, NULL) < (2, 10)` is **`true`**, NOT NULL, because column 1 already decided `<`! And `(1, 2) < (1, NULL)` is `NULL`!)
   - For `(a1, a2) = (b1, b2)`: `(a1 = b1) AND (a2 = b2)`.
   - For `(a1, a2) <> (b1, b2)`: `(a1 <> b1) OR (a2 <> b2)`.
   - If any operand contains a `BoundSubqueryExpression`, expand AFTER `PromoteScalarSubqueryExpression` (using the Item 06 deferred-expansion pattern so subqueries run once!).
2. **`RowExpr` in `ROW(...) IS [NOT] NULL`**:
   - **PG SQL standard subtlety** (`NullTest::argisrow = true`):
     - `ROW(a, b) IS NULL` is true iff **ALL** fields are NULL (`a IS NULL AND b IS NULL`)!
     - `ROW(a, b) IS NOT NULL` is true iff **ALL** fields are NOT NULL (`a IS NOT NULL AND b IS NOT NULL`)!
     - Note: `(1, NULL) IS NULL` is **`false`** AND `(1, NULL) IS NOT NULL` is **`false`**! (Unlike scalar `IS NULL` vs `IS NOT NULL`, row `IS NULL` and `IS NOT NULL` are NOT complements when some fields are NULL and some are non-NULL!)
3. **`ROW(...) = ROW(...)` / `(a, b) IN (SELECT x, y FROM ...)` (`ROWCOMPARE_SUBLINK` / `SubLink`)**:
   - Notice `SubLink` with `MULTIEXPR_SUBLINK` / `ANY_SUBLINK` (`(a, b) IN (SELECT x, y ...)`): PG parses `testexpr` as `AND` of `OpExpr` (`a = $1 AND b = $2`) or `RowExpr`! Ensure `BuildDependentJoin` / `BindExpression` handles multi-column `testexpr` cleanly!

### Part B: `INTERVAL` & `TIMETZ` Hash/Equality/Ordering
1. **`INTERVAL` (`16` bytes: `{TimeOffset time; int32 day; int32 month;}`)**:
   - In PG (`interval_cmp_internal` in `timestamp.c`):
     ```c
     int128 span = (int128) iv->time + (int128) iv->day * USECS_PER_DAY + (int128) iv->month * INT64CONST(30) * USECS_PER_DAY;
     ```
     (`'1 day'::interval = '24 hours'::interval` AND `'1 month'::interval = '30 days'::interval`!)
   - Notice: because `interval_cmp_value` maps EVERY `Interval` canonically to a single `__int128` (`span` in microseconds!), TWO intervals are `=` iff their `span`s are equal, `<` iff `span_a < span_b`, and `hash_interval` hashes `span`!
   - Thus `INTERVAL` hash, equality, sorting, `MIN`/`MAX`, `GROUP BY`, `DISTINCT`, `HashJoin`, and `WINDOW` only need a 128-bit `IntervalSpan(const uint8_t *bytes16)` helper in `src/core/`! (Wait: check overflow: PG `interval_cmp_value` uses `int128`, and `int32 month * 30 * 86400e6` fits well inside signed `__int128`!).
2. **`TIMETZ` (`12` bytes on wire/PG: `{TimeOffset time; int32 zone;}`)**:
   - In PG (`timetz_cmp_internal` in `date.c`):
     - Primary key: normalized UTC time `t = timetz->time + (int64) timetz->zone * USECS_PER_SEC`!
     - **CRITICAL TIE-BREAKER**: If normalized UTC times are EQUAL (`'08:00+00'::timetz` vs `'09:00+01'::timetz`), in PG:
       - `timetz_eq` (`=`) returns **`true`** (same UTC instant -> equal in hash join / `GROUP BY` / `DISTINCT`!),
       - `timetz_cmp` (`ORDER BY` / `<`) breaks ties by **`zone` descending**? Wait: let's verify PG's exact `timetz_cmp_internal` in `date.c`! (`t1 - t2`, and if equal, `timetz1->zone > timetz2->zone ? -1 : ...` or `zone1 - zone2` — note in PG `timetz` has a well-known quirk where `timetz_eq` treats `08:00+00 = 09:00+01` as equal for `=`/`hash`, while `timetz_cmp` breaks ties on `zone`!). Verify exact PG `date.c` behavior with `psql` before implementing `TIMETZ` ordering!

### Part C: Arrays (`ArrayExpr` & `= ANY(array_col)`)
1. **Type representation**:
   - Bind 1D PostgreSQL array types (`INT2ARRAY`, `INT4ARRAY`, `INT8ARRAY`, `FLOAT4ARRAY`, `FLOAT8ARRAY`, `NUMERICARRAY`, `BOOLARRAY`, `TEXTARRAY`, `VARCHARARRAY`, `DATEARRAY`, `TIMESTAMPARRAY`, etc.) as `LogicalTypeId::LIST` (or `ARRAY`) backed by a `VARBINARY` / serialized offset+element buffer in `PhysicalType::STRING` (`VecStringRef` pointing to `[uint32_t nelems, bool has_nulls, null_bitmap, ...elements...]`) OR PG `ArrayType*` pass-through!
   - Wait: storing canonical `ArrayType` varlena bytes in `PhysicalType::STRING` (`kCapPassThroughSafe`) makes **zero-copy heap deform** and **PG `HostScalarFunction` compatibility** instantaneous!
   - Native kernels in `src/core/`:
     - `kArrayConstruct`: constructs canonical 1D array blob from `N` scalar step operands.
     - `kArrayAnyOp` / `kArrayAllOp` (`x op ANY(array_col)` / `x op ALL(array_col)`): loops over elements of the array slot per row with SQL 3-valued logic (empty array -> `false` for `ANY`, `true` for `ALL`; NULL element makes `ANY` yield `NULL` if no element was `true`, and `ALL` yield `NULL` if no element was `false`!).

---

## 3. Architecture & Layer-Boundary Design

- `src/core/`:
  - `LogicalType`: add `Interval` / `Timetz` comparison/hash canonicalizer helpers (`IntervalToSpan128`, `TimetzToUtcAndZone`) in `src/core/types/` (pure math on fixed 16-byte / 12-byte structs, 100% PG-free!).
  - Add `NativeKernelId::kArrayConstruct`, `kArrayAnyOp`, `kArrayAllOp` (and `LogicalType::List(elem_type)` / `ARRAY` tag).
- `src/postgres/`:
  - `query_binder_expr.cpp`: handle `RowExpr`, `RowCompareExpr`, row-level `NullTest`, dynamic `ArrayExpr`, and dynamic `ScalarArrayOpExpr`.
  - `type_binder.cpp`: enable `kCapByteHashEq` / `kCapByteOrderable` (or custom hash/cmp dispatch in executor) on `INTERVAL` and `TIMETZ`, plus bind 1D arrays!
- `src/executor/`:
  - `tuple_data_ops_hash_cmp.cpp`, `tuple_data_ops_agg.cpp`, `physical_order.cpp`, `physical_top_n.cpp`, `physical_window.cpp`: add `LogicalTypeId::INTERVAL` and `LogicalTypeId::TIMETZ` cases to `HashRow` / `MatchRow` / `CompareRow` / `MIN`/`MAX`! (Note: `TdcColumnDesc` / `SortKeyDesc` only need a small `flags` bit or `TdcColumnKind::INTERVAL` / `TdcColumnKind::TIMETZ` since `STRING_REF` or `FIXED_BYTES` already stores their 16/12 bytes!).

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/binding/query_binder_expr.cpp`**
   - Handle `IsA(pg_expr, NullTest)` with `test->argisrow`: unwrap `RowExpr` fields `f_0..f_{n-1}` and emit `AND(f_i IS NULL)` for `IS_NULL`, `AND(f_i IS NOT NULL)` for `IS_NOT_NULL` (including nested `RowExpr`!).
   - Handle `IsA(pg_expr, RowCompareExpr)`: decompose `largs` vs `rargs` into balanced SQL 3-valued lexicographical `BoundCaseExpression` (with deferred expansion if any operand contains a subquery!).
   - Handle `IsA(pg_expr, RowExpr)` in `ROW(...) = ROW(...)` / `NullTest` / `COALESCE` / `IS DISTINCT FROM` (note: top-level `SELECT ROW(a, b)` composite record output stays on PG unless composite `TupleDesc` output is built — reject top-level composite `ROW(...)` cleanly).
   - Handle non-constant `ArrayExpr` (1D) via `kArrayConstruct` and dynamic `ScalarArrayOpExpr` via `kArrayAnyOp` / `kArrayAllOp`.
2. **`src/core/types/logical_type.hpp` & `src/postgres/types/type_binder.cpp`**
   - Add helper capability / `INTERVAL` & `TIMETZ` canonical hash/cmp support (`kCapIntervalCanonical` or explicit `LogicalTypeId::INTERVAL` / `TIMETZ` dispatch in `tuple_data_ops_hash_cmp.cpp`, `physical_order.cpp`, `physical_window.cpp`, `comparison_kernels.cpp`).
   - Update `TypeBinder` for 1D arrays (`typelem != InvalidOid && typlen == -1`).
3. **`src/executor/row_store/tuple_data_ops_hash_cmp.cpp`, `tuple_data_ops_agg.cpp`, `physical_order.cpp`, `physical_top_n.cpp`, `physical_window.cpp`**
   - Hash/compare `INTERVAL` via `IntervalToSpan128` and `TIMETZ` via PG's `timetz_eq` / `timetz_cmp` semantics (`zone`-independent hash/eq, `zone` tie-break order).
   - Support `MIN`/`MAX` on `INTERVAL` & `TIMETZ`.

---

## 5. Parallelism, Memory & Spill Considerations

- Canonical `INTERVAL` and `TIMETZ` hashing uses fixed 16-byte/12-byte values stored in existing `STRING_REF` or `INT128` slots — works identically across parallel `HashJoin`, `HashAggregate`, `Order`, `TopN`, `Window`, and spilled partitions.
- Dynamic array buffers use `DataChunk` string arena (zero cross-process pointer issues; serialized safely if spilled in `TupleDataCollection`).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `(a, b) < (c, d)`, `(a, b) >= (10, 20)`, `(a, b) = (c, d)` with NULLs (`(1, NULL) < (2, 0)` == `true`, `(1, 0) < (1, NULL)` == `NULL`), `ROW(a, b) IS NULL`, `ROW(a, b) IS NOT NULL` (`expect_yaap=True`).
- `SELECT iv, COUNT(*), MIN(iv), MAX(iv) FROM t_iv GROUP BY iv ORDER BY iv;` with `'1 day'::interval` and `'24 hours'::interval` and `'1 month'::interval` vs `'30 days'::interval` (`expect_yaap=True`).
- `HashJoin` and `DISTINCT` on `INTERVAL` and `TIMETZ` (`'08:00+00'::timetz` vs `'09:00+01'::timetz`) (`expect_yaap=True`).
- `SELECT id FROM t WHERE val = ANY(arr_col)` and `val <> ALL(ARRAY[a, b, NULL])` including empty arrays `{}` and NULL elements (`expect_yaap=True`).
- Across `workers=(1, 4)`.
