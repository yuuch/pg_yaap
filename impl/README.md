# pg_yaap Fallback Elimination & Feature Expansion Roadmap (`impl/`)

Reference audit: `/Users/chenyunwen/sloud_ws/yaap_compat_test/FALLBACK_AND_CAPABILITY_BOUNDARIES_ANALYSIS.md`
Baseline branch: `origin/main` (`6dfe84a`, including PR #35 `feat/streaming-output-sink` and PR #36 `fix30bugs`).

---

## Status Mapping Against Fallback Analysis Report

### Already Completed on `origin/main` (`6dfe84a`)

| Report Section | Item | Resolution on `origin/main` |
|---|---|---|
| §3.5 | Non-top-level `FETCH FIRST n ROWS WITH TIES` | Completed in PR #35 (`db5c28e`). `PhysicalOrder` evaluates `WITH TIES` at top level and inside subqueries; `ValidateWithTiesLimits` in `src/postgres/binding/plan_capability_validator.cpp:1138-1164` allows `LIMIT ... WITH TIES` anywhere directly above `ORDER_BY`. |
| §4.3.4 (part 1) | `BPCHAR` trailing-space trimming in hash/eq/cmp/agg/window | Completed in PR #36 (`679ce25`, `b250ecd`). `tuple_data_ops_hash_cmp.cpp`, `tuple_data_ops_agg.cpp`, `physical_hash_aggregate.cpp`, `physical_window.cpp`, and `comparison_kernels.cpp` trim trailing `0x20` for `BPCHAR`. |
| §4.5.2 (part 1) | `COUNT(DISTINCT float4/float8)` | Completed in PR #36 (`6845b0e`). `HashFloat32CanonicalBits` / `HashFloat64CanonicalBits` handle `-0.0` and `NaN`, and `plan_capability_validator.cpp:790-798` allows `COUNT(DISTINCT)` on any deterministic hash-eq type. |

---

### Actionable Feature Items (18 Items)

#### Wave 1 — Stopgap Fallback Elimination & High-ROI Host/Core Fixes (Items 01–12)

| # | Report Ref | Design Doc | Summary | Status |
|---|---|---|---|---|
| 01 | §3.2 | [01_limit_zero_and_null.md](./01_limit_zero_and_null.md) | Decouple `has_limit` from `limit_count > 0`; support `LIMIT 0`, `LIMIT NULL` / `LIMIT ALL`, and `OFFSET`-only | Implemented |
| 02 | §3.8 | [02_lag_lead_default_cast.md](./02_lag_lead_default_cast.md) | Coerce `LAG`/`LEAD` 3rd argument (`default`) via `CastOrAdoptType` in `BindWindow` & `BindExpression` | Implemented |
| 03 | §3.3 | [03_string_minmax_collation.md](./03_string_minmax_collation.md) | Pass `collation_oid` into `TdcAggregateDesc` (`MIN_STRING`/`MAX_STRING`) and relax validator default-collation check | Implemented |
| 04 | §3.1 | [04_single_join_runtime_enforcement.md](./04_single_join_runtime_enforcement.md) | Enforce `0 -> NULL`, `>1 -> ERRCODE_CARDINALITY_VIOLATION` at runtime in `PhysicalHashJoin`/`PhysicalCrossProduct`; remove 210-line static proof | Implemented |
| 05 | §3.4 + §4.7d | [05_dummy_scan_bare_having_and_values.md](./05_dummy_scan_bare_having_and_values.md) | Add `PhysicalDummyScan` and `PhysicalValuesScan` for bare `HAVING`, `FROM`-less `SELECT`, and `VALUES (...)` | Implemented |
| 06 | §3.9 | [06_subquery_in_macro_expanded_exprs.md](./06_subquery_in_macro_expanded_exprs.md) | Add `kIsFalse`/`kIsNotFalse` kernels and defer `NULLIF`/`DistinctExpr`/`ScalarArrayOpExpr` expansion until after `PromoteScalarSubqueryExpression` | Implemented |
| 07 | §3.6 | [07_window_filter_clause.md](./07_window_filter_clause.md) | Support `WindowFunc::aggfilter` (`FILTER (WHERE ...)`) for window aggregate functions | Implemented |
| 08 | §3.7 | [08_window_range_offset_frames.md](./08_window_range_offset_frames.md) | Support `RANGE` forward `CURRENT ROW .. UNBOUNDED FOLLOWING` and numeric/date/interval offset frames | Implemented |
| 09 | §3.10 | [09_explain_analyze_and_ddl_hook.md](./09_explain_analyze_and_ddl_hook.md) | Per-operator `EXPLAIN ANALYZE` actual rows/timing telemetry + clean removal of ASCII DDL prefix skip | Implemented |
| 10 | §4.3.1–4.3.2 | [10_sql_value_function_and_minmax_expr.md](./10_sql_value_function_and_minmax_expr.md) | Resolve `SQLValueFunction` via runtime leaf at `ExecutorStart` + native `MinMaxExpr` (`GREATEST`/`LEAST`) kernels | Implemented |
| 11 | §4.1 + §8 | [11_param_extern_prepared_queries.md](./11_param_extern_prepared_queries.md) | Support `PARAM_EXTERN` (`$1, $2`) via Custom Plan constant folding + Generic Plan runtime resolution at `ExecutorStart` | Implemented |
| 12 | §5.1–5.2 | [12_virtual_generated_columns_and_temp_tables.md](./12_virtual_generated_columns_and_temp_tables.md) | Inline PG 18 `VIRTUAL` generated columns in `QueryBinder` (with correlated decorrelation fix) + scan `TEMP TABLE` under `requires_leader_only` | Implemented |

#### Wave 2–3 — Heavy AP Engine Features (Items 13–18)

| # | Report Ref | Design Doc | Summary | Status |
|---|---|---|---|---|
| 13 | §4.2 | [13_partitioned_tables_parallel_scan.md](./13_partitioned_tables_parallel_scan.md) | Declarative partitioned parent table expansion, static partition pruning, attname remapping, multi-relid parallel scan | Implemented |
| 14 | §4.3.3–4.3.5 | [14_row_expr_interval_timetz_and_arrays.md](./14_row_expr_interval_timetz_and_arrays.md) | `RowExpr`/`RowCompareExpr`, `INTERVAL`/`TIMETZ` normalized hash/order, non-constant `ArrayExpr` & `= ANY(array_col)` | Implemented |
| 15 | §4.5 | [15_aggregates_filter_distinct_and_builtins.md](./15_aggregates_filter_distinct_and_builtins.md) | Aggregate `FILTER (WHERE ...)`, general multi-`DISTINCT` aggs, `BOOL_*`/`BIT_*`/`VAR_*`/`STDDEV_POP`/`STRING_AGG`/`ARRAY_AGG`/ordered-set aggs, cap relaxation | Implemented |
| 16 | §4.6 | [16_window_functions_complete.md](./16_window_functions_complete.md) | `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`/`NTILE`/`PERCENT_RANK`/`CUME_DIST`, `GROUPS` frames, `EXCLUDE` modes | Implemented |
| 17 | §4.7a–4.7c | [17_distinct_on_setop_all_and_tablesample.md](./17_distinct_on_setop_all_and_tablesample.md) | `DISTINCT ON`, `INTERSECT ALL` / `EXCEPT ALL` multiset operators, `TABLESAMPLE SYSTEM / BERNOULLI` | Implemented |
| 18 | §4.4 | [18_lateral_nested_decorrelation_array_sublink_recursive_cte.md](./18_lateral_nested_decorrelation_array_sublink_recursive_cte.md) | `LATERAL` subqueries, cross-level nested delim join propagation, `ARRAY(SELECT ...)`, `WITH RECURSIVE` CTEs | Implemented |

---

### Permanent By-Design Fallbacks (Out of Scope)

The following remain permanently delegated to PostgreSQL per `FALLBACK_AND_CAPABILITY_BOUNDARIES_ANALYSIS.md` §§5.3–5.4 and §6:
1. **RLS (`hasRowSecurity` / `securityQuals`) and `security_barrier` views** (§5.3) — avoids reimplementing PG leakproof security barriers.
2. **Non-Heap Table AMs (`relam != HEAP_TABLE_AM_OID`), FDWs, unpopulated materialized views, sequences** (§5.4) — `PhysicalSeqScan` & LLVM deform target Heap pages directly.
3. **DML/DDL, `FOR UPDATE / FOR SHARE` row locks, `hasModifyingCTE`** (§6.1).
4. **`VOLATILE` and `PROPARALLEL_UNSAFE / RESTRICTED` functions** (§6.2).
5. **General PostgreSQL Set-Returning Functions (`funcretset`, `opretset`, `RTE_FUNCTION`)** (§6.3).
6. **`SCROLL` / `WITH HOLD` / `BACKWARD` / `REWIND` / `MARK-RESTORE` cursors and `CURSOR_OPT_FAST_PLAN`** (§6.4).
7. **Arbitrary-precision `NUMERIC` ($p > 38$, $s > 18$, negative scale) and constrained `CoerceToDomain`** (§6.5).
8. **MVCC system columns (`xmin`/`xmax`/`cmin`/`cmax`) and hashing/sorting on non-deterministic ICU collations** (§6.6).
