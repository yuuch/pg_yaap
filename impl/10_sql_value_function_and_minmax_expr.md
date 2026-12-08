# Item 10: `SQLValueFunction` (`CURRENT_DATE`, `CURRENT_TIMESTAMP`, etc.) & `MinMaxExpr` (`GREATEST` / `LEAST`)

**Report Reference**: §4.3.1 (`GREATEST` / `LEAST`) + §4.3.2 (`SQLValueFunction`)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder_expr.cpp:1593-1594`:
  - `T_SQLValueFunction` (`CURRENT_DATE`, `CURRENT_TIME`, `CURRENT_TIMESTAMP`, `LOCALTIME`, `LOCALTIMESTAMP`, `CURRENT_ROLE`, `CURRENT_USER`, `USER`, `SESSION_USER`, `CURRENT_CATALOG`, `CURRENT_SCHEMA`) is not handled and throws `"Unsupported expression node tag: ..."`.
  - `T_MinMaxExpr` (`GREATEST(...)`, `LEAST(...)`) is not handled and throws `"Unsupported expression node tag: ..."`.

---

## 2. PostgreSQL Semantics & Edge Cases

### Part A: `SQLValueFunction`
1. **All 15 `SQLValueFunctionOp` variants** (`SVFOP_CURRENT_DATE`, `SVFOP_CURRENT_TIME[_N]`, `SVFOP_CURRENT_TIMESTAMP[_N]`, `SVFOP_LOCALTIME[_N]`, `SVFOP_LOCALTIMESTAMP[_N]`, `SVFOP_CURRENT_ROLE`, `SVFOP_CURRENT_USER`, `SVFOP_USER`, `SVFOP_SESSION_USER`, `SVFOP_CURRENT_CATALOG`, `SVFOP_CURRENT_SCHEMA`):
   - `SVFOP_CURRENT_DATE` returns `DATE` (depends on `GetCurrentTransactionStartTimestamp()` + session `TimeZone`).
   - `SVFOP_CURRENT_TIMESTAMP[(n)]` / `SVFOP_LOCALTIMESTAMP[(n)]` return `TIMESTAMPTZ` / `TIMESTAMP` with precision typmod `svf->typmod`!
   - `SVFOP_CURRENT_TIME[(n)]` returns `TIMETZ` with typmod `svf->typmod`; `SVFOP_LOCALTIME[(n)]` returns `TIME`.
   - `SVFOP_CURRENT_USER` / `SVFOP_CURRENT_ROLE` / `SVFOP_USER` / `SVFOP_SESSION_USER` / `SVFOP_CURRENT_CATALOG` / `SVFOP_CURRENT_SCHEMA` return `NAME` (`NAMEDATALEN` fixed-length string — already supported via `NAMEOID` in `TypeBinder`!).
2. **Plan caching & transaction/role invariants (CRITICAL)**:
   - Because `CURRENT_TIMESTAMP` / `CURRENT_DATE` / `CURRENT_TIME` / `LOCALTIMESTAMP` return the *current transaction's* start time, baking them as constants into a `PlannedStmt` MUST set `PlannedStmt->transientPlan = true` (so `plancache.c` never reuses the cached plan across transactions or after `SET TIME ZONE` / transaction start)!
   - Role functions (`CURRENT_USER`, `CURRENT_ROLE`, `USER`, `SESSION_USER`, `CURRENT_SCHEMA`) MUST set `PlannedStmt->transientPlan = true` (or `dependsOnRole = true` + `transientPlan = true`) so `SET ROLE` / `SET search_path` never serves stale folded constants!
   - Let's verify how PG `evaluate_expr` / `ExecEvalSQLValueFunction` evaluates `SQLValueFunction`: calling `ExecEvalSQLValueFunction` (or `ExecInitExpr` + `ExecEvalExpr` in a short-lived `EState`) directly produces the exact `Datum` + `isnull` for all 15 `svf->op` cases!

### Part B: `MinMaxExpr` (`GREATEST` / `LEAST`)
1. **NULL handling**:
   - SQL standard / PostgreSQL: ignore `NULL` arguments; return `NULL` **if and only if** every argument is `NULL` (differs from `<`/`>` which are strict on NULL!).
2. **Type unification & `DECIMAL` typmod**:
   - PG parser already wraps args with implicit casts to `mm->minmaxtype`, EXCEPT untyped `NUMERIC` literals/columns may have different scales (`GREATEST(num_10_2, 1.2345, 5)`). Reconcile untyped `DECIMAL` branches just like `CaseExpr` (`ReconcileUntypedDecimalBranches` + `CastOrAdoptType`) so all children share the same `LogicalType` (bank + scale)!
3. **Ordering rules per type**:
   - **Signed integers (`INT8`, `INT16`, `INT32`, `INT64`), `UINT32` (`OID`), `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`**: plain numeric `<` / `>`.
   - **`DECIMAL` (`INT64` and `INT128`)**: plain integer `<` / `>` IS PostgreSQL's exact order even for `-Infinity`, `+Infinity`, `NaN` (`kDecimalNegInfinity < finite < kDecimalInfinity < kDecimalNaN`, so `GREATEST(1.0, 'NaN'::numeric) = 'NaN'` and `LEAST(1.0, 'NaN'::numeric) = 1.0`!). Still call `arena.MarkDecimalMayHaveSpecial()` / propagate decimal special flag cleanly!
   - **`FLOAT32` / `FLOAT64`**: MUST use PostgreSQL float ordering where `NaN > +Infinity > finite > -Infinity` and `-0.0 == +0.0` (Wait: in PG `GREATEST(-0.0::float8, 0.0::float8)` or `LEAST('NaN'::float8, 1.0)` — `float8_lt` / `CompareDoublePg` orders `NaN` as greatest!).
   - **`BOOLEAN`**: `false < true`.
   - **`VARCHAR` / `BPCHAR` / `TEXT`**:
     - Must respect `mm->inputcollid` (using `PgEdgeCodec::CompareTextCollation` / host callback, OR bytewise `std::memcmp` when collation is C/POSIX/pg_c_utf8!) AND `BPCHAR` trailing-space trimming!
     - Note: if `mm->inputcollid` is a non-deterministic ICU collation, check `TypeBinder::ComputeStringCapabilities` — wait: `GREATEST`/`LEAST` on non-deterministic collation needs collation-aware comparison (or reject non-det ICU in validator/binder if not deterministic — check PG `minmax` semantics!).
   - **Other PG types (`INTERVAL`, `TIMETZ`, `UUID`, `VARBINARY`, `EXTERNAL`)**:
     - `UUID` / `VARBINARY`: unsigned bytewise lexicographical (`memcmp` + length).
     - `INTERVAL` / `TIMETZ` / host types: either normalized 128-bit compare (Item 14) or delegate per-pair comparison via `HostRuntimeBridge` / reject unsupported external types cleanly in `FunctionBinder` / `PlanCapabilityValidator`.

---

## 3. Architecture & Layer-Boundary Design

- `src/core/`:
  - Add `NativeKernelId::kMinMax` (with `KernelBindData` carrying `sub_op = is_least ? 1 : 0`, `flags = trim_spaces ? 1 : 0`, and optional `i32 = collation_oid`? Wait: `src/core/` MUST stay PG-free, so for non-C collations either pass a `HostScalarFunction` / host string-compare callback OR keep C-collation native (`kMinMax`) and non-C collation strings either via `HostRuntimeBridge` / `BoundFunction`!).
  - Look at how `kCmpStrOrder` works right now in `src/core/functions/kernels/comparison_kernels.cpp`! Let's check how `kCmpStrOrder` handles non-C collations in `src/core/`: if `kCmpStrOrder` uses C-collation bytewise in core and `HOST_ADAPTER` for non-C collations (or `HostCompare` callback), `MinMaxExpr` can follow the **exact same pattern**!
  - Even better: in `src/postgres/binding/query_binder_expr.cpp`, for non-C collation strings or host-only types (`INTERVAL`, `TIMETZ`), we can either:
    1. Use `kMinMax` native kernel for ALL fixed numeric/bool/date/timestamp/time/decimal/float/uuid/varbinary + C-collation strings (`VARCHAR`/`BPCHAR`), AND
    2. Use a small `HostRuntimeBridge` / `PgEdgeCodec` compare callback (or macro-expand 2-arg `CASE` when `n == 2`? No — `CASE` clones args, whereas `HostScalarFunction` or `kMinMax` with a registered host comparator evaluates N args in 1 step with zero cloning!).
- `src/postgres/`:
  - `query_binder_expr.cpp`: handle `T_SQLValueFunction` and `T_MinMaxExpr`.
  - `optimizer_plan_bundle.hpp` + `optimizer_registry.cpp` + `pg_yaap.c`: propagate `is_transient` & `depends_on_role` to `PlannedStmt::transientPlan` & `PlannedStmt::dependsOnRole`.

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/binding/query_binder.hpp` & `optimizer_plan_bundle.hpp` & `pg_yaap.c`**
   - Add `bool is_transient_ = false;`, `bool depends_on_role_ = false;` on `QueryBinder` (propagated from child binders to parent) and on `OptimizerPlanBundle`.
   - Pass them into `pg_yaap_build_plannedstmt`: set `result->transientPlan = ...` and `result->dependsOnRole = ...`.
2. **`src/postgres/binding/query_binder_expr.cpp` (`T_SQLValueFunction`)**
   - Add helper `BindSQLValueFunction(SQLValueFunction *svf)`:
     - Use PG's `ExecInitExpr((Expr *) svf, NULL)` + `ExecEvalExpr(exprstate, econtext, &isnull)` (or `CreateStandaloneExprContext()` with `FreeExecutorState`/`FreeExprContext`) to evaluate `svf` once to `(Datum d, bool isnull)`!
     - Mark `is_transient_ = true;` on `QueryBinder`; if `svf->op` is `SVFOP_CURRENT_ROLE / SVFOP_CURRENT_USER / SVFOP_USER / SVFOP_SESSION_USER / SVFOP_CURRENT_SCHEMA`, also mark `depends_on_role_ = true;`.
     - Return `BindConstDatum(svf->type, svf->typmod, InvalidOid, static_cast<uintptr_t>(d), isnull)`.
3. **`src/core/functions/function_signature.hpp`, `function_registry.cpp`, `control_kernels.cpp`, `expr_compiler.cpp`, `expr_executor.cpp`**
   - Add `NativeKernelId::kMinMax` (variadic >= 1 arg, all args unified to `return_type`; `bind_data.sub_op = is_least ? 1 : 0`, `bind_data.flags` bit 0 = `trim_spaces`).
   - Implement `MinMaxFn` in `control_kernels.cpp`:
     - Iterate over `step.n_args` (`program.GetArg(step, i)`), handling both constant and vector operands and `EvalValidityMask`!
     - Track per-row `has_value` bitmask; row is NULL iff `!has_value`.
     - Types: `UINT8` (bool/tinyint), `INT16`, `INT32`, `UINT32`, `INT64` (including `DECIMAL` 64-bit, `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`), `INT128` (including `DECIMAL` 128-bit), `FLOAT32`/`FLOAT64` (using `CompareFloatPg` / `NaN > +Inf`), `STRING` (C-collation bytewise with optional trailing-space trim for `BPCHAR` / raw bytes for `VARBINARY`/`UUID`).
     - Propagate `decimal_special` flag on output when `out_type.id == DECIMAL` and any input may have special values!
   - Also check `ExprExecutor` (`expr_executor.cpp`): ensure `default_null_behavior = false` on `kMinMax` skips automatic NULL intersection across arguments (otherwise `GREATEST(1, NULL)` would return `NULL` instead of `1`!).
   - Also check `SerializedExprStep::n_args` > `kExprStepInlineArgs` (`3`): `ExprProgram::extra_args` ALREADY supports arbitrary `n_args` via `program.GetArg(step, idx)`! Verify `ExprCompiler` emits `extra_args` cleanly for `n_args >= 4`.
4. **`src/postgres/binding/query_binder_expr.cpp` (`T_MinMaxExpr`)**
   - Bind all `mm->args`.
   - Determine `ret_lt` via `TypeBinder::BindType(mm->minmaxtype, -1, mm->minmaxcollid, type_registry_)`, and call `ReconcileUntypedDecimalBranches(ret_lt, child_ptrs)`.
   - Cast each child to `ret_lt` via `CastOrAdoptType`.
   - If `ret_lt` is supported natively (`IsIntegral`, `UINTEGER`, `BOOLEAN`, `DECIMAL`, `FLOAT32/64`, `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`, `VARBINARY`, or C-collation `VARCHAR`/`BPCHAR`): emit `kMinMax`!
   - What about non-C deterministic collation `VARCHAR`/`BPCHAR` (`GREATEST(a, b)` in `en_US.UTF-8`)?
     - Add a lightweight `PgEdgeCodec` / `HostScalarFunction` multi-arg comparator or `pg_minmax_text_coll` host function registered in `pg_scalar_function.cpp` using `mm->inputcollid`, OR add a `kMinMax` host-bridge compare hook! Using a `HostScalarFunction` (via `MakeHostScalarBinding`? Wait: `GREATEST`/`LEAST` has no PG `func_oid` in `pg_proc`!) — so adding a `HostBridgeCompareText` function pointer in `HostRuntimeBridge` (just like `host_runtime_bridge.hpp` does for PG-free core->host calls!) OR a dedicated `pg_yaap` `HostScalarFunction` built in `FunctionBinder::BindMinMaxStringCollation` handles arbitrary N-arg `GREATEST`/`LEAST` under ANY deterministic collation cleanly!
   - Also check `PlanCapabilityValidator`: ensure `MinMaxExpr` arguments & return type are validated cleanly (including rejecting non-deterministic collations if not supported).

---

## 5. Parallelism, Memory & Spill Considerations

- `SQLValueFunction` folds once per execution (`transientPlan = true`), so all workers receive identical folded constants with zero cross-worker divergence (e.g. `CURRENT_TIMESTAMP` returns identical transaction timestamp across all workers, matching PG!).
- `MinMaxExpr` kernel is stateless vectorized evaluation inside `ExprExecutor`, running in parallel across all workers with zero heap allocation per row (except output string copies into chunk arena).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT CURRENT_DATE, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP(2), LOCALTIMESTAMP, LOCALTIME, CURRENT_TIME, CURRENT_USER, SESSION_USER, CURRENT_CATALOG, CURRENT_SCHEMA;` (`expect_yaap=True`)
- Prepared statement caching check: `PREPARE p_ts AS SELECT CURRENT_TIMESTAMP; EXECUTE p_ts;` in two separate transactions (sleep 0.05s between) -> verify timestamp advances (NOT stuck on stale plan-cache constant!).
- `SELECT GREATEST(a, b, c), LEAST(a, b, c) FROM t` across:
  - `INT2`/`INT4`/`INT8`, partial NULLs, all NULLs
  - `NUMERIC(10,2)` + `1.2345` + `NaN` + `±Infinity` (64-bit & 128-bit banks!)
  - `FLOAT8` (`NaN`, `±Infinity`, `-0.0`, `+0.0`)
  - `DATE`, `TIMESTAMP`, `TIMESTAMPTZ`
  - `TEXT` under `"C"` and `"en_US.UTF-8"` (in `test_utf8` DB!) and `"en-US-x-icu"`, and `BPCHAR` with trailing spaces
  - 5+ arguments (`GREATEST(1, NULL, 5, 3, 2, 4)` -> tests `ExprProgram::extra_args`!)
- Across `workers=(1, 4)`.
