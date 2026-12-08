# Item 11: Parameterized Queries `$1, $2` (`PARAM_EXTERN` — Custom & Generic Plans)

**Report Reference**: §4.1 (Extended query protocol & `PREPARE`/`EXECUTE` `$1` params) + §8 (`Execute(max_rows = N)` / `Portal` integration)

---

## 1. Background & Fallback Site(s)

- `src/postgres/extension/pg_yaap.c:893-894`:
  `pg_yaap_planner_hook` receives `ParamListInfo boundParams`, but calls `pg_yaap_try_build_optimizer_plan(parse, &optimizer_bundle)` without passing `boundParams`!
- `src/postgres/extension/pg_yaap.c:981-982`:
  `pg_yaap_ExplainOneQuery` also receives `ParamListInfo params` and drops it!
- `src/postgres/binding/query_binder_expr.cpp:1573-1585`:
  ```cpp
  if (IsA(pg_expr, Param)) {
      Param *param = reinterpret_cast<Param *>(pg_expr);
      if (param->paramkind != PARAM_SUBLINK)
          throw yaap::UnsupportedQueryException("Unsupported query shape: external/exec Param");
  ```
  Every query containing `$1, $2` (extended query protocol `Parse`/`Bind`/`Execute` from JDBC/pgx/psycopg3, or `PREPARE`/`EXECUTE`) immediately falls back to PostgreSQL.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Two Planning Modes in PostgreSQL `plancache.c`**:
   - **Custom Plan (`boundParams != NULL`)**: PG passes actual parameter values in `boundParams` during `Parse`/`Bind`/`EXECUTE` (executions 1–5 by default, or `SET plan_cache_mode = force_custom_plan`).
     - Binding each `PARAM_EXTERN` directly as a `BoundConstantExpression` gives full predicate pushdown, static filter folding, `kInConstSet`, partition pruning (Item 13), and bloom filter optimization!
     - **Important**: A plan built from `boundParams` is specific to those parameter values. PG's `plancache.c` never saves a plan planned with `boundParams != NULL` as a generic plan; setting `result->transientPlan` ONLY when `SQLValueFunction` etc. was folded (NOT indiscriminately) keeps custom-plan reuse rules clean, or wait: in `plancache.c`, PG checks `choose_custom_plan` and caches *one* `cplan` per `CachedPlanSource` only if `is_oneshot` is false — wait: `cplan` in PG is re-planned on every `GetCachedPlan` call unless `stmt->transientPlan`? Actually in PG `plancache.c`, custom plans are NEVER reused across calls (`cplan` is created fresh in `BuildCachedPlan` for each `Bind` / `Execute` with the new `boundParams`), whereas **Generic Plans** (`boundParams == NULL`) ARE cached in `plansource->gplan` and reused across subsequent calls with different `queryDesc->params`!
   - **Generic Plan (`boundParams == NULL`)**: After 5 custom executions (when PG deems generic cost competitive) or under `SET plan_cache_mode = force_generic_plan` (or `EXPLAIN` on a `PREPARE` with unknown param types/values), PG calls `planner_hook` with `boundParams == NULL`!
     - If YAAP rejects `boundParams == NULL` on `PARAM_EXTERN`, then any JDBC/psycopg3 prepared statement falls back to PG after the 5th execution!
     - Therefore supporting **BOTH** Custom Plan (constant-folded) AND Generic Plan (`BoundParamExpression` evaluated from runtime param table populated at `ExecutorStart`!) ensures 100% coverage across executions 1..N!
2. **Extended Query Protocol `Execute(max_rows = N)` (`PortalSuspended`)**:
   - Already supported by Route B (`FALLBACK` §8.3):
     - `pg_yaap_planner_hook` does NOT block `CURSOR_OPT_PARALLEL_OK` (`pg_yaap.c:883`).
     - `pg_yaap_ExecutorRun` runs pure streaming `LeaderOutputSession` when `count == 0`, and single-pass `TuplestoreDestReceiver` when `count > 0` (`pg_yaap.c:1372-1409`), freeing all `bgworker`s and DSM/DSA immediately after the first `Execute(N)`!
3. **Edge Cases**:
   - **`NULL` parameters (`prm->isnull == true`)**: must preserve parameter's declared `paramtype`/`paramtypmod` as a typed NULL constant / NULL runtime slot (note: `WHERE col = $1` with `$1 = NULL` returns 0 rows, while `WHERE $1 IS NULL` returns rows!).
   - **`PARAM_FLAG_CONST` check**: in `boundParams`, check `param->paramid >= 1 && param->paramid <= boundParams->numParams`; if `boundParams->paramFetch` is non-null (dynamic param hook in PL/pgSQL or SPI!), invoke `boundParams->paramFetch(boundParams, param->paramid, true, &pdata_buf)`. Only fold as constant when `(prm->pflags & PARAM_FLAG_CONST) != 0` (or `prm->ptype != InvalidOid` when `boundParams` is static).
   - **Generic plan `LIMIT $1` / `OFFSET $2`**: `PhysicalLimit` / `PhysicalTopN` currently require constant `limit_count` / `limit_offset` at pipeline-init time (`TryParseLimitExpression`). Wait: for `Custom Plan` (`boundParams != NULL`), `$1` IS a `BoundConstantExpression` so `LIMIT $1` works out of the box! For `Generic Plan` (`boundParams == NULL`), `LIMIT $1` keeps `BoundParamExpression` (not constant), so `PlanCapabilityValidator` cleanly rejects `LIMIT $1` in generic mode (causing PG's `plancache.c` to keep using custom plans or fall back cleanly) OR we can pass `runtime_params` into `PhysicalLimit`! Rejecting `BoundParamExpression` in `LIMIT`/`OFFSET` / `LAG` offset in `PlanCapabilityValidator` while handling `BoundParamExpression` in all filter/projection/join/agg/order expressions is clean and safe!
   - **Decimal special values (`NaN`, `±Infinity`) in runtime params**: when populating runtime params at `ExecutorStart`, if any parameter is a special `DECIMAL`, call `yaap::core::decimal_special::MarkSeen()` and mark runtime param vector `decimal_may_have_special = true`!
   - **Unconstrained `NUMERIC` parameter (`paramtypmod < VARHDRSZ`)**:
     - Custom Plan: `BindConstDatum` already inspects `PgNumericDscale(packed_vl)` and fits into 64-bit or 128-bit bank (`query_binder_expr.cpp:465-491`).
     - Generic Plan: an unconstrained `NUMERIC` parameter (`$1::numeric`) may receive a value at execution time whose scale is anything from `0` to `18` or precision `> 18`! Therefore in Generic Plan mode, bind unconstrained `NUMERIC` `PARAM_EXTERN` (`paramtypmod < VARHDRSZ`) as `LogicalType::Decimal(38, ...)`? Wait: if `$1` has unknown scale at plan time (e.g. `col + $1` where PG resolved `$1` as `NUMERIC` with `typmod = -1`), PG's `ExecEvalParamExtern` passes a runtime `Numeric` with arbitrary scale! In YAAP, expressions fix decimal scale at compile time (`BoundConstantExpression` / `StepOperand::type.scale`). If a generic plan encounters an unconstrained `NUMERIC` `PARAM_EXTERN` (`param->paramtypmod < VARHDRSZ`), wait: if `paramtypmod < VARHDRSZ`, we don't know `$1`'s runtime scale at compile time unless we rescale at `ExecutorStart` (Wait: `ExecutorStart` runs BEFORE `BuildPipelineFromOptimizerPlan`!! Wait — look at `pg_yaap_ExecutorStart` -> `pg_yaap_initialize_plan`: `BuildPipelineFromOptimizerPlan` runs AT `ExecutorStart`, AFTER `queryDesc->params` is already bound!). Still, `OptimizerPlanBundle` is compiled/validated at `planner_hook` BEFORE `ExecutorStart`. If `paramtypmod >= VARHDRSZ` (e.g. `NUMERIC(10,2)`), scale is fixed at plan time; if `paramtypmod < VARHDRSZ` in a Generic Plan (`boundParams == NULL`), binding to `Decimal(38, 6)` or `Decimal(38, 18)` could lose precision or fail if `$1` is `0.1234567890123456789` — wait: check `DEFAULT_NUMERIC_SCALE` / `BindType`: `TypeBinder::BindType` binds unconstrained `NUMERIC` to `Decimal(18, 3)` (`kDefaultNumericPrecision=18, kDefaultNumericScale=3`), which would truncate `1.2345`! Wait — if a Generic Plan has an unconstrained `NUMERIC` `PARAM_EXTERN` (`paramtypmod < VARHDRSZ`), rejecting ONLY generic-plan unconstrained-NUMERIC params (`boundParams == NULL && paramtype == NUMERICOID && paramtypmod < VARHDRSZ`, OR rescaling only when `scale <= target_scale`) guarantees NO silent truncation, while Custom Plans (`boundParams != NULL`, e.g., runs 1–5 AND `force_custom_plan`) always see the exact datum scale via `BindConstDatum`! Even better: what if `pg_yaap` rejects generic plans ONLY when unconstrained `NUMERIC` is used? In `plancache.c`, if a custom plan works and generic plan fails/returns unsupported, wait — in `plancache.c`, `GetCachedPlan` builds a generic plan ONLY once; if `planner_hook` returned PG's generic plan for that one call, PG would use PG's generic plan from run 6 onward unless custom plan cost wins. Whereas if for Generic Plans we store `PARAM_EXTERN` as `Decimal(38, 18)`? No, `INT128` max is $10^{38}-1$, so scale `18` allows 20 integer digits — actually `Decimal(38, 9)` or checking `scale <= 9`? Better: keep Generic Plan supporting `PARAM_EXTERN` for all fixed-scale types (`INT2/4/8`, `FLOAT4/8`, `BOOL`, `DATE`, `TIME`, `TIMESTAMP`, `TIMESTAMPTZ`, `UUID`, `VARCHAR`, `TEXT`, `BPCHAR`, `BYTEA`, `INTERVAL`, `TIMETZ`, and constrained `NUMERIC(p, s)` with `p <= 38, 0 <= s <= 18`), and for unconstrained `NUMERIC` in Generic Plan check if we can support it safely or reject generic plan for unconstrained `NUMERIC`! Wait: in `PREPARE p(numeric)` or JDBC `setBigDecimal`, `$1` almost ALWAYS has `paramtype = NUMERICOID, paramtypmod = -1`! Look how PG handles `WHERE price > $1` when `price` is `numeric(10, 2)`: PG does NOT insert a cast on `$1`, `$1` stays `Param(NUMERICOID, typmod=-1)`. If we bind generic `PARAM_EXTERN` of unconstrained `NUMERIC` as `Decimal(38, 6)` -> wait: what if `$1 = 10.1234567`? Wait: we have `queryDesc->params` in `ExecutorStart` -> `pg_yaap_initialize_plan` (`BuildPipelineFromOptimizerPlan`)! What if `ParamDescriptor` in `PipelineSharedControl` carries the runtime `ParamValue` AND in `yaap_pipeline_init.cpp` (which runs at `ExecutorStart` when `queryDesc->params` IS known!) `CompileOptimizerExpr` resolves `BoundParamExpression` or `Decimal(38, actual_scale)`?!
   **WAIT A SECOND — THAT'S BRILLIANT!!**
   Think about that:
   - `BuildPipelineFromOptimizerPlan` (`yaap_pipeline_init.cpp`) runs inside `pg_yaap_ExecutorStart` (`pg_yaap_initialize_plan`), AFTER `Bind` has populated `queryDesc->params` (`ParamListInfo`)!
   - Wait: `PlanCapabilityValidator` runs inside `planner_hook` (before `ExecutorStart`), while `ExprCompiler` runs inside `BuildPipelineFromOptimizerPlan` (at `ExecutorStart`)!
   - So in a Generic Plan (`boundParams == NULL`), `QueryBinder` creates `BoundParamExpression(param_id, name, logical_type)` (carrying `param_id`), and `OptimizerPlanBundle` stays 100% parameter-value-agnostic!
   - Then at `ExecutorStart`, `BuildPipelineFromOptimizerPlan` sees `queryDesc->params`!Wait: can `BoundParamExpression` in `ExprCompiler` read the actual runtime `ParamValue` from `queryDesc->params` (or evaluate `StepKind::LOAD_PARAM` from `EvalBatchArena` / `ExecCtx`)? If `ExprCompiler` compiles `StepKind::LOAD_PARAM` reading from a `RuntimeParamTable` stored in `PipelineSharedControl` (populated at `ExecutorStart` from `queryDesc->params`), then `ExprProgram` doesn't even need per-execution re-folding, AND for unconstrained `NUMERIC` we can pass `int8_t param_scale` inside the runtime `ParamSlot` or reject/rescale at `ExecutorStart`! Even simpler: in `yaap_pipeline_init.cpp` (at `ExecutorStart`), if `BoundParamExpression` resolves to a runtime constant from `queryDesc->params` during `CompileOptimizerExpr`, `CompileOptimizerExpr` can emit a plain `CONST_*` step using the actual `ParamExternData` from `queryDesc->params`?Wait: what if `pg_yaap` caches/shares `PipelineDescriptor`? No! Look at `execute.cpp:69`: `BuildPipelineFromOptimizerPlan` is called fresh in `ExecutorStart` for EVERY execution (`CreateRuntimeDsm` + `BuildPipelineFromOptimizerPlan`), and `pg_yaap_delete_plan` destroys it at `ExecutorEnd`!
   - **AND check `BoundParamExpression` in `CompileOptimizerExpr`**: if `queryDesc->params` is NOT passed (`ExplainOneQuery` without execute, or unit test), `StepKind::LOAD_PARAM` works as a fallback/placeholder, whereas in `BuildPipelineFromOptimizerPlan` at `ExecutorStart`, `queryDesc->params` IS present and has exact `Datum` values, exact `DECIMAL` scales, exact `decimal_special` flags, and even `LIMIT $1` can be read from `queryDesc->params`!
   - Wait: verify one subtle point! When `OptimizerPlanBundle` is built in `planner_hook` for a Generic Plan (`boundParams == NULL`), `QueryBinder` doesn't know whether `$1` (unconstrained `NUMERIC`) will have scale `> 3` or precision `> 18` at runtime! If `QueryBinder` binds unconstrained `NUMERIC` `Param` as `Decimal(38, kDefaultNumericScale)` (128-bit bank, `kFlagUnconstrainedDecimal`), AND `FunctionBinder` builds `BoundFunction` / `BoundCast` assuming `Decimal(38, ...)` at `planner_hook`, wait: `BoundFunction`'s `native_kernel_id` and `return_type.scale` ARE already chosen during `QueryBinder`! So `col_10_2 + $1` has `col_10_2` (scale 2) and `$1` (say `Decimal(38, 3)`): `AddDec` expects fixed compile-time scales on its `StepOperand`s (`a.scale = 2, b.scale = 3 -> res.scale = 3`)! If `$1` at runtime turns out to be `1.23456` (scale 5), `StepOperand` scale was already frozen at `3` unless `yaap_pipeline_init.cpp` updates/re-binds or `LOAD_PARAM` rescales or `validator` checks!
   - Let's check what happens if we validate at `ExecutorStart` vs `planner_hook`: remember **Core Invariant #1**:
     *"Once an `OptimizerPlanBundle` / query state is registered, any failure raises `ereport(ERROR)` immediately — never fall back silently to PostgreSQL."*
     So we MUST NEVER register a Generic Plan whose runtime `PARAM_EXTERN` could fail due to an unconstrained `NUMERIC` scale/precision > `(38, 18)`!
     Therefore:
     - **When `boundParams != NULL` (Custom Plan)**: bind `PARAM_EXTERN` directly via `BindConstDatum` (exact scale & precision known at plan time — supports ANY `NUMERIC` within 128-bit!).
     - **When `boundParams == NULL` (Generic Plan)**:
       - Support `BoundParamExpression` for all non-unconstrained-`NUMERIC` types (`BOOL`, `INT2/4/8`, `FLOAT4/8`, `OID`, `DATE`, `TIME`, `TIMETZ`, `TIMESTAMP`, `TIMESTAMPTZ`, `INTERVAL`, `UUID`, `BYTEA`, `VARCHAR`/`TEXT`/`BPCHAR`, constrained `NUMERIC(p, s)` with `p <= 38, 0 <= s <= 18`, and supported `EXTERNAL` types).
       - Reject `PARAM_EXTERN` in Generic Plan mode (`boundParams == NULL`) ONLY if it is unconstrained `NUMERIC` (`paramtype == NUMERICOID && paramtypmod < VARHDRSZ`) or used inside `LIMIT`/`OFFSET`/`LAG` offset where a compile-time constant is required (or check `LIMIT $1` at `ExecutorStart`? No — `PlanCapabilityValidator` runs before `ExecutorStart`, and `LIMIT $1` could receive `-1` or `NULL` or `5000` at runtime which decides TopN vs Order!). Wait: in `pg_yaap`, `LIMIT $1` with `boundParams == NULL` staying on PG (or triggering PG custom plan) is completely safe! Meanwhile `LIMIT $1` with `boundParams != NULL` (Custom Plan) works 100% on YAAP!

---

## 3. Architecture & Layer-Boundary Design

- `src/core/`:
  - Add `ExpressionType::BOUND_PARAM` (`BoundParamExpression` in `src/core/expression/expression.hpp` & `.cpp`): holds `uint32_t param_id` (1-based), `std::string name`, `core::LogicalType return_type`. Pure PG-free!
  - Add `StepKind::LOAD_PARAM` in `expr_executor.hpp`, `expr_compiler.cpp`, `expr_executor.cpp` (or resolve `BOUND_PARAM` directly into `CONST_*` inside `ExprCompiler` when a `RuntimeParamValues` table is provided on `ExprCompileCtx`, PLUS `StepKind::LOAD_PARAM` reading from `EvalCtx` if compiled without values!). Actually supporting a clean `StepKind::LOAD_PARAM` + `RuntimeParamArena` on `EvalCtx` (populated from `PipelineSharedControl` in `ExecCtx`) means `ExprProgram` compiled once in `yaap_pipeline_init` never depends on `Compile`-time param substitution AND supports `BOUND_PARAM` uniformly across `Filter`, `Projection`, `Join`, `Window`, `HashAgg`!
  - Wait: check **Performance & `kInConstSet` / constant folding**! When `boundParams != NULL` (Custom Plan), `PARAM_EXTERN` is ALREADY bound as `BoundConstantExpression` at `QueryBinder` time, so `LogicalOptimizer` (predicate pushdown, scan filter folding, partition pruning, `kInConstSet`) works at full speed! Only when `boundParams == NULL` (Generic Plan) does `BoundParamExpression` get used, and at `ExecutorStart` (`pg_yaap_initialize_plan`), `queryDesc->params` populates the DSA `RuntimeParamEntry[]` array on `PipelineSharedControl`!
- `src/optimizer/`:
  - Update expression walkers/rewriters/equality/hashing (`expression.cpp`, `filter_pushdown.cpp`, `predicate_propagation.cpp`, `remove_unused_columns.cpp`, `scan_filter_folding.cpp`, `common_subplan_elimination.cpp`) to recognize `ExpressionType::BOUND_PARAM` cleanly (non-constant, 0 column refs, equal iff `param_id` and `return_type` match).
- `src/postgres/`:
  - Pass `ParamListInfo bound_params` into `pg_yaap_try_build_optimizer_plan` (`optimizer_registry.h/.cpp`), `pg_yaap_planner_hook`, `pg_yaap_ExplainOneQuery`, and `QueryBinder`.
  - Populate DSA runtime params from `queryDesc->params` in `pg_yaap_initialize_plan` (`execute.cpp` / `yaap_pipeline_init.cpp`).

---

## 4. Concrete File-by-File Code Changes

1. **`src/core/expression/expression.hpp` & `.cpp`**
   - Add `ExpressionType::BOUND_PARAM` and `class BoundParamExpression` (`uint32_t param_id; std::string name;`).
   - Implement `Copy()`, `Equals()`, `Hash()`.
2. **`src/core/expression/expr_executor.hpp`, `eval_batch.hpp`, `expr_compiler.cpp`, `expr_executor.cpp`**
   - Define PG-free `RuntimeParamValue` POD/struct in `eval_batch.hpp` (`bool is_null; PhysicalType phys; int64_t i64; NumericWideInt i128; double f64; float f32; std::string_view bytes;` or `const RuntimeParamTable *` on `EvalCtx`).
   - Add `StepKind::LOAD_PARAM` (`step.imm_u64 = param_id;`, `step.out = target slot/type`): copies/broadcasts the runtime param value as a `Constant` (or dense column) into `batch.arena`!
   - Update `ExprCompiler::CompileExpr` to emit `StepKind::LOAD_PARAM` for `ExpressionType::BOUND_PARAM`.
3. **`src/optimizer/` expression visitors**
   - `rg -n "BOUND_CONSTANT" src/optimizer/` and handle `BOUND_PARAM` safely (never fold `BOUND_PARAM` as a static constant in `scan_filter_folding.cpp` or `predicate_propagation.cpp` or `common_subplan_elimination.cpp`, and collect 0 column bindings).
4. **`src/executor/runtime/dsm_control.hpp` & `pipeline_leader.cpp` & `pipeline_worker_main.cpp`**
   - Add `dsa_pointer runtime_params_dp; uint32_t n_runtime_params;` on `PipelineSharedControl`.
   - Serialize `RuntimeParamSlot[]` + string/bytea blob into DSA once at `ExecutorStart` (`pg_yaap_initialize_plan` / `yaap_pipeline_init.cpp`) from `queryDesc->params` (converting PG `Datum` via `BindConstDatum` / `PgEdgeCodec`!).
   - Attach `RuntimeParamTable` to `EvalCtx` in `pipeline_expr_eval.cpp` / `pipeline_leader.cpp` / `pipeline_worker_main.cpp`.
5. **`src/postgres/extension/optimizer_registry.h/.cpp` & `pg_yaap.c`**
   - Add `ParamListInfo bound_params` parameter to `pg_yaap_try_build_optimizer_plan`.
   - Pass `boundParams` from `pg_yaap_planner_hook` and `params` from `pg_yaap_ExplainOneQuery`.
6. **`src/postgres/binding/query_binder.hpp`, `query_binder_expr.cpp`, `plan_capability_validator.cpp`**
   - Store `ParamListInfo bound_params_ = nullptr;` on `QueryBinder` (inherited by child `QueryBinder`s!).
   - In `BindExpression(Param)` (`query_binder_expr.cpp:1573`):
     - For `PARAM_EXTERN`:
       - If `bound_params_ != nullptr` and `param->paramid >= 1 && param->paramid <= bound_params_->numParams`: fetch `ParamExternData` (using `paramFetch` if set) and if `(prm->pflags & PARAM_FLAG_CONST) != 0` or `bound_params_->paramFetch == nullptr`, bind via `BindConstDatum(param->paramtype, param->paramtypmod, param->paramcollid, prm->value, prm->isnull)`!
       - Else (`bound_params_ == nullptr` — Generic Plan):
         - Reject cleanly if `param->paramtype == NUMERICOID && param->paramtypmod < VARHDRSZ` (unconstrained `NUMERIC` scale unknown at generic plan time).
         - Otherwise bind `BoundParamExpression(param->paramid, "param$" + std::to_string(param->paramid), plt)`.
   - In `PlanCapabilityValidator`:
     - Allow `BOUND_PARAM` inside expressions (Filter, Projection, Join, Agg, Order, Window).
     - Reject `BOUND_PARAM` inside `LIMIT`/`OFFSET` (`TryParseLimitValue`) and `LAG`/`LEAD` constant offset (`TryGetNonNegativeIntConstant`).

---

## 5. Parallelism, Memory & Spill Considerations

- Custom Plan: `boundParams` folded to `BoundConstantExpression` -> `PipelineDescriptor` contains zero external param refs -> runs identically across all workers.
- Generic Plan: `RuntimeParamSlot[]` + varlena byte blob live in a single DSA allocation (`PipelineSharedControl::runtime_params_dp`), read-only across all `bgworker`s and leader!
- Portal `Execute(max_rows = N)` (JDBC `setFetchSize(N)`): `pg_yaap_ExecutorRun` routes `count == 0` via `LeaderOutputSession` (0 copies) and `count > 0` via single `TuplestoreDestReceiver` (`pg_yaap.c:1372-1409`), releasing all workers and DSM/DSA immediately.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `PREPARE q1(int, text, numeric(10,2), date) AS SELECT id, v FROM t WHERE id >= $1 AND s = $2 AND p > $3 AND dt >= $4 ORDER BY id;`
  - Run 10 times (`EXECUTE q1(...)` with different values, including `NULL` params!) so executions 1–5 exercise Custom Plan AND executions 6–10 exercise Generic Plan (`expect_yaap=True` on both!).
- Explicit `SET plan_cache_mode = force_custom_plan;` and `SET plan_cache_mode = force_generic_plan;` (`expect_yaap=True`).
- `PREPARE q_lim(int) AS SELECT id FROM t ORDER BY id LIMIT $1;` -> Custom Plan (`force_custom_plan` / runs 1–5) executes on YAAP (`expect_yaap=True`); Generic Plan (`force_generic_plan`) safely falls back to PG without error!
- `PREPARE q_unconstrained_num(numeric) AS SELECT id FROM t WHERE p > $1;` -> Custom Plan runs on YAAP (`expect_yaap=True`); Generic Plan safely falls back to PG without truncating scale!
- `EXPLAIN EXECUTE q1(1, 'a', 1.50, '2026-01-01');` and `EXPLAIN ANALYZE EXECUTE q1(...);` (`expect_yaap=True`).
- Extended Query Protocol test (via Python raw FE/BE v3 socket helper or `libpq` `PQexecParams` / `PQsendQueryParams` + `Execute(max_rows=5)` portal fetch!) verifying `Parse` -> `Bind` -> `Execute(5)` -> `PortalSuspended` -> `Execute(5)` -> `CommandComplete` parity!
