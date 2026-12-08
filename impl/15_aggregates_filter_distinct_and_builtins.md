# Item 15: Aggregate `FILTER`, General Multi-`DISTINCT`, Extended Builtins, and Cap Relaxation

**Report Reference**: §4.5 (Aggregate `FILTER`, multi-expression `SUM/AVG/COUNT(DISTINCT ...)`, extended aggregates, `CUBE`/distinct cap relaxation)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder_expr.cpp:1410-1412`:
  ```cpp
  if (agg->aggorder != nullptr || agg->aggfilter != nullptr ||
      agg->aggvariadic || agg->aggsplit != AGGSPLIT_SIMPLE)
      throw yaap::UnsupportedQueryException("Unsupported query shape: complex Aggref (ORDER BY / FILTER / VARIADIC / split)");
  ```
- `src/postgres/binding/plan_capability_validator.cpp:30, 790-799`:
  - `kMaxDistinctAggsPerGroupBy = 8`.
  - Rejects `ba.is_distinct` whenever `!ba.bound_agg.IsCount() || ba.children.size() != 1` (so `SUM(DISTINCT x)`, `AVG(DISTINCT x)`, `STRING_AGG(DISTINCT ...)`, `COUNT(DISTINCT a, b)` are rejected!).
- `src/postgres/binding/query_binder_agg_window.cpp:200`: `CUBE` capped at 16 parts (`2^16 = 65536` grouping sets).
- `src/core/functions/aggregate_function.cpp`: lacks native kernels for `BOOL_AND`, `BOOL_OR`, `BIT_AND`, `BIT_OR`, `BIT_XOR`, `STDDEV_POP`, `VAR_SAMP`, `VAR_POP`, `CORR`, `COVAR_POP`, `COVAR_SAMP`, `STRING_AGG`, `ARRAY_AGG`, `PERCENTILE_CONT`, `PERCENTILE_DISC`, and `Aggref` `ORDER BY` inside `STRING_AGG`/`ARRAY_AGG`.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Aggregate `FILTER (WHERE ...)`**:
   - Rows where `filter_expr` is `false` or `NULL` do NOT update that aggregate's state, while still contributing their `GROUP BY` keys (a group whose every row is filtered out by `FILTER` still exists in `GROUP BY` output with initial aggregate state: `0` for `COUNT`/`COUNT(*)`, `NULL` for `SUM`/`AVG`/`MIN`/`MAX`/`BOOL_AND`/etc.!).
   - Ungrouped aggregate (`SELECT COUNT(*) FILTER (WHERE cond) FROM empty_or_filtered_table`) still returns 1 row (`0` for `COUNT`, `NULL` for others)!
2. **General `DISTINCT` aggregates (`SUM(DISTINCT x)`, `AVG(DISTINCT x)`, `MIN/MAX(DISTINCT x)`, `STRING_AGG(DISTINCT s, ',')`, `COUNT(DISTINCT (a, b))` / `COUNT(DISTINCT a)`)**:
   - Note: `MIN(DISTINCT x)` / `MAX(DISTINCT x)` are semantically identical to `MIN(x)` / `MAX(x)`!
   - `SUM(DISTINCT x)` / `AVG(DISTINCT x)`: deduplicate `(group_keys, x)` (skipping `NULL` `x`), then sum/avg over unique non-NULL `x` per group (matching `NaN`/`±Infinity` deduplication on `DECIMAL` & `FLOAT`!).
   - Multi-column `COUNT(DISTINCT a, b)`: PG allows `COUNT` only with 1 arg? Actually PG rejects `COUNT(DISTINCT a, b)` unless written `COUNT(DISTINCT ROW(a, b))` — supporting composite keys in the distinct hash table handles `(a, b)` cleanly too!
   - What if a query has `SELECT grp, COUNT(DISTINCT a), SUM(DISTINCT b), AVG(DISTINCT a) FROM t GROUP BY grp`? Notice `COUNT(DISTINCT a)` and `AVG(DISTINCT a)` can even share one deduplication keyset `(grp, a)`!
3. **Extended Aggregate Functions**:
   - `BOOL_AND` (`booland_statefunc`) / `BOOL_OR` (`boolor_statefunc`): `1`-byte state `{seen_nonnull, val}`, skip NULLs, empty -> NULL.
   - `BIT_AND` / `BIT_OR` / `BIT_XOR` (`int2`, `int4`, `int8`): `{has_val, bits}`, skip NULLs, empty -> NULL.
   - `STDDEV_POP`, `VAR_SAMP`, `VAR_POP` (`int2/4/8`, `float4/8`, `numeric`): Welford / Chan parallel combine algorithm (`{count, mean, m2}` or `{N, sum, sum_sq}` in `long double` / `NumericWideInt`, matching PG's `N == 0 -> NULL`, `SAMP && N == 1 -> NULL`, `POP && N == 1 -> 0`!). Note: `STDDEV_SAMP` (`STDDEV`) already exists in `agg_state_kernels.hpp` — `VAR_SAMP`, `VAR_POP`, `STDDEV_POP` share the exact same parallel state!
   - `CORR(y, x)`, `COVAR_POP(y, x)`, `COVAR_SAMP(y, x)`: 2-argument aggregate (`{count, mean_x, mean_y, c_xy, m2_x, m2_y}`), skip row whenever EITHER `x` or `y` is NULL! Check `COVAR_SAMP` `N <= 1 -> NULL`, `CORR` `denom == 0 -> NULL`.
   - `STRING_AGG(val, delim [ORDER BY ...])` & `ARRAY_AGG(val [ORDER BY ...])`: per-group variable-length buffer (or `TupleDataCollection` / local vector state in `PhysicalHashAggregate`), supporting `ORDER BY` via in-state sort on `Finalize`!
   - Ordered-set aggregates (`PERCENTILE_CONT`, `PERCENTILE_DISC`, `MODE`): per-group array accumulation + `std::nth_element` / sort + linear interpolation on `Finalize`.
4. **Cap relaxation**:
   - Replace fixed `kMaxDistinctAggsPerGroupBy = 8` (or fixed-size bitset in `PhysicalHashAggregate`) with dynamic vector / `uint64_t` bitmask (supporting up to 64 or unlimited distinct aggs per `GROUP BY`).

---

## 3. Architecture & Layer-Boundary Design

- `src/core/`:
  - Add `BoundAggregateExpression::filter_expr` (`std::unique_ptr<Expression>`) and `std::vector<OrderByNode> order_by;` on `BoundAggregateExpression` (`expression.hpp`).
  - Register new built-in aggregates (`bool_and`, `bool_or`, `bit_and`, `bit_or`, `bit_xor`, `var_samp`, `var_pop`, `stddev_pop`, `corr`, `covar_samp`, `covar_pop`, `string_agg`, `array_agg`) in `AggregateRegistry` (`aggregate_function.cpp` + `agg_state_kernels.hpp`).
- `src/executor/`:
  - **`FILTER (WHERE ...)`**: Add `uint16_t filter_col_idx` (`UINT16_MAX` if none) to `AggFuncDesc` / `TdcAggregateDesc`. In `PhysicalHashAggregate` / `PhysicalPerfectHashAggregate`: compute filter expressions into input chunk slots, skip `Update` (both regular and distinct deduplication!) whenever `filter_col` is NULL or `false`, **after** ensuring the group row itself exists in the hash table!
  - **General `DISTINCT` aggregates**: `PhysicalHashAggregate` ALREADY implements a secondary distinct deduplication hash table (currently hardcoded to increment `COUNT_DISTINCT_NONNULL`!). Generalize that secondary pass so each distinct-keyset deduplicates `(group_idx, distinct_key)` and feeds the deduplicated values directly into ANY `TdcAggKind` (`COUNT`, `SUM`, `AVG`, `STRING_AGG`, `ARRAY_AGG`, etc.)!
  - **2-arg & ordered/collection aggregates (`CORR`/`COVAR`/`STRING_AGG`/`ARRAY_AGG`)**:
    - Extend `TdcAggKind` + `TdcAggregateDesc` (`arg2_col_idx`, `order_keys_dp`, `n_order_keys`, and per-group DSA/arena state pointer for `STRING_AGG`/`ARRAY_AGG`/`PERCENTILE`).

---

## 4. Concrete File-by-File Code Changes

1. **`src/core/expression/expression.hpp/.cpp` & `src/core/functions/aggregate_function.{hpp,cpp}` & `agg_state_kernels.hpp`**
   - Add `filter_expr` and `agg_orders` to `BoundAggregateExpression`.
   - Implement Welford/Chan 2-var kernels (`CorrState`, `CovarState`), `BoolAndOrState`, `BitAndOrXorState`, `VarPopSampState`, `StddevPopState` in `agg_state_kernels.hpp` and register in `AggregateRegistry`.
2. **`src/postgres/binding/query_binder_expr.cpp` & `query_binder_agg_window.cpp` & `plan_capability_validator.cpp`**
   - Bind `agg->aggfilter` (promote subqueries!) and `agg->aggorder` (`SortGroupClause` + `agg->args` target entries, distinguishing `resjunk` order keys from aggregate value args!).
   - Relax `plan_capability_validator.cpp`: allow `ba.filter_expr`, allow `ba.is_distinct` for `SUM`/`AVG`/`MIN`/`MAX`/`COUNT`/`STRING_AGG`/`ARRAY_AGG`, support dynamic `distinct_count > 8`.
3. **`src/executor/row_store/tuple_data_layout.hpp`, `tuple_data_ops_agg.cpp`, `physical_hash_aggregate.cpp`, `physical_perfect_hash_aggregate.cpp`, `yaap_opt_translator_nodes_scan_agg.cpp`**
   - Wire `filter_col_idx` (note: group creation MUST still happen even if all aggs in a row fail their `FILTER`!).
   - Generalize distinct deduplication in `physical_hash_aggregate.cpp` to dispatch to any underlying agg state update (`SUM`, `AVG`, `COUNT`, etc.), and support dynamic distinct bitmasks (`> 8`).
   - Add `STRING_AGG`/`ARRAY_AGG` accumulation + combine + ordered finalize.

---

## 5. Parallelism, Memory & Spill Considerations

- Every aggregate state remains combinable (`Init` / `Update` / `Combine` / `Finalize`) across parallel workers and spilled hash-agg partitions!
- For `STRING_AGG`/`ARRAY_AGG`/`PERCENTILE`: allocate per-state buffer chunks in a per-partition/DSA arena (`MemoryContext` or DSA dynamic list) and merge in `Combine` (remembering `Finalize` runs once per group after all workers combine). Track allocated bytes against `RuntimeAcquireExternalBytes` so tight memory budgets stay accurate!

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT grp, COUNT(*) FILTER (WHERE x > 0), SUM(x) FILTER (WHERE flag), AVG(x) FILTER (WHERE x IS NOT NULL) FROM t GROUP BY grp;` (including groups where 100% of rows fail `FILTER` -> group still appears with `0`/`NULL`!).
- `SELECT COUNT(*) FILTER (WHERE false) FROM t;` and from empty table -> returns 1 row `0`.
- `SELECT grp, SUM(DISTINCT x), AVG(DISTINCT x), COUNT(DISTINCT x), COUNT(DISTINCT y) FROM t GROUP BY grp;` (with `DECIMAL`, `FLOAT8` `-0.0`/`NaN`, `INT`).
- `SELECT BOOL_AND(flag), BOOL_OR(flag), BIT_AND(bits), BIT_OR(bits), BIT_XOR(bits), STDDEV_POP(x), VAR_SAMP(x), VAR_POP(x), CORR(x, y), COVAR_POP(x, y), COVAR_SAMP(x, y) FROM t GROUP BY grp;`
- `SELECT grp, STRING_AGG(s, ',' ORDER BY id DESC), ARRAY_AGG(x ORDER BY id) FROM t GROUP BY grp;`
- `> 8` distinct aggregates in one `GROUP BY`.
- Across `workers=(1, 4)` and tight `64MB` memory spill!
