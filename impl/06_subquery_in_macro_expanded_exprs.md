# Item 06: Subqueries Inside `NULLIF`, `IS DISTINCT FROM`, `IS [NOT] FALSE`, and `ScalarArrayOpExpr`

**Report Reference**: §3.9 (LHS containing subquery in macro-expanded expressions)

---

## 1. Background & Fallback Site(s)

Four expression bindings in `src/postgres/binding/query_binder_expr.cpp` throw `UnsupportedQueryException` whenever `ExpressionContainsSubquery(...)` is true, because they call `expr->Copy()` to clone an operand multiple times:
1. `DistinctExpr` host-adapter fallback (`query_binder_expr.cpp:877`): native-kernel types already rewrite to `CmpKind::IS_DISTINCT` (no clone!), but host-adapter types (e.g. `INTERVAL`, non-C strings) fall through to a `CASE` tree calling `Copy()`.
2. `NullIfExpr` (`query_binder_expr.cpp:912`): expands `NULLIF(a, b)` into `CASE WHEN a = b THEN NULL ELSE a END`, cloning `a`.
3. `ScalarArrayOpExpr` (`query_binder_expr.cpp:1036`): expands `lhs = ANY(ARRAY[...])` / `lhs <> ALL(ARRAY[...])` into `OR`/`AND` of comparisons, cloning `lhs` per array element.
4. `BooleanTest` (`IS_FALSE` / `IS_NOT_FALSE`) (`query_binder_expr.cpp:1133`): expands into `CASE WHEN arg IS NULL THEN ... WHEN arg THEN ...`, cloning `arg`.

Because `BoundSubqueryExpression` holds a `std::unique_ptr<LogicalOperator>`, `Copy()` refuses (and cloning a subquery would re-execute it per branch).

---

## 2. PostgreSQL Semantics & Edge Cases

1. **`IS FALSE` / `IS NOT FALSE`** (PG `BooleanTest`):
   - `NULL IS FALSE` -> `false` (never NULL!)
   - `false IS FALSE` -> `true`
   - `true IS FALSE` -> `false`
   - `NULL IS NOT FALSE` -> `true` (never NULL!)
   - `false IS NOT FALSE` -> `false`
   - `true IS NOT FALSE` -> `true`
2. **`NULLIF(a, b)`**:
   - Evaluates `a` **once** (or conceptually once; in SQL with pure subqueries, scalar subquery evaluates once per outer row via `JOIN_SINGLE`).
   - Returns `NULL` (of `NullIfExpr` result type) if `a = b` is true; otherwise returns `a` (cast to `NullIfExpr` result type).
   - Special care: if `a` is `DECIMAL` untyped, `ReconcileUntypedDecimalBranches(ret_lt, {a.get()})` must still run on the expanded `a`!
3. **`a IS DISTINCT FROM b`** (host-adapter fallback, e.g., non-C strings, `INTERVAL`, `TIMETZ`, external types):
   - Both NULL -> `false`.
   - Exactly one NULL -> `true`.
   - Neither NULL -> `NOT (a = b)` using the PG equality operator `opfuncid` + `inputcollid`.
4. **`lhs op ANY/ALL(ARRAY[c1, c2, ...])`**:
   - If `elems` is empty: `false` for `ANY`, `true` for `ALL`.
   - If RHS array is NULL `Const`: `NULL::boolean`.
   - Otherwise `ANY` -> `OR` across `elems`, `ALL` -> `AND` across `elems`.
   - Prefix slice optimization (`SUBSTRING(col, 1, k) IN (...)`): only applies when `lhs` is a column ref (`IsPrefixSliceExpr`), so subquery `lhs` skips prefix slice cleanly and expands post-promotion.
   - Note: What if `PromoteScalarSubqueryExpression` promotes `lhs` (`BOUND_SUBQUERY`) into a `BoundColumnRefExpression` joined via `JOIN_SINGLE`? Then `Copy()` inside the post-promotion macro expansion ONLY clones a tiny `BoundColumnRefExpression` referencing that single joined column, and `ExprCompiler` even emits `kInConstSet` if `lhs` is a `BoundColumnRefExpression` compared against `= ANY(...)`!

---

## 3. Architecture & Layer-Boundary Design

Split cleanly into two parts:
- **Part A (Native `kIsFalse` / `kIsNotFalse` kernels in `src/core/`)**:
  - Eliminates the `BooleanTest` macro expansion completely for ALL queries (faster + zero `Copy()` + works identically whether `arg` contains a subquery or not!).
- **Part B (Post-promotion deferred expansion in `src/postgres/binding/`)**:
  - No `src/optimizer/` or `src/executor/` changes needed! Deferred marker expressions ONLY exist temporarily between `BindExpression` and `PromoteScalarSubqueryExpression` inside `QueryBinder`, and are ALWAYS expanded into standard `BoundCaseExpression` / `BoundConjunctionExpression` / `BoundFunctionExpression` nodes before `BindQuery` finishes.
  - Also add a defensive check in `PlanCapabilityValidator::ValidateExpression` rejecting any `"__deferred_*"` internal marker if one ever escaped (invariant guard!).

---

## 4. Concrete File-by-File Code Changes

1. **`src/core/functions/function_signature.hpp`, `function_registry.cpp`, `src/core/functions/kernels/control_kernels.cpp`, `builtin_kernels.hpp`, `expr_compiler.cpp`**
   - Add `NativeKernelId::kIsFalse` and `NativeKernelId::kIsNotFalse` (`"is_false"`, `"is_not_false"`, `Boolean -> Boolean`, `default_null_behavior = false` — crucial! Because `NULL IS FALSE` is `false` and `NULL IS NOT FALSE` is `true`, NEVER propagate input NULL bit to output!).
   - Implement `IsFalseFn<Invert>` in `control_kernels.cpp` (exact SIMD/word-wise loop mirroring `IsNullFn`: output is always valid (`valid = all 1s`), `IS FALSE` = `(valid && !val)`, `IS NOT FALSE` = `(!valid || val)`).
   - Register in `FunctionRegistry` and handle in `ExprCompiler` (ensure `default_null_behavior = false` skips generic null propagation in `ExprExecutor`!).
2. **`src/postgres/binding/query_binder_expr.cpp`**
   - In `BooleanTest`: for `IS_FALSE` / `IS_NOT_FALSE`, emit `kIsFalse` / `kIsNotFalse` directly (removing the `ExpressionContainsSubquery` throw and `Copy()`!).
   - Extract helpers (shared between bind-time fast path and post-promotion deferred expansion):
     - `ExpandDistinctExprCase(std::unique_ptr<Expression> eq_expr)`: builds the `CASE` tree using `eq_expr`'s two children (guaranteed subquery-free when called!).
     - `ExpandNullIfCase(std::unique_ptr<Expression> a, std::unique_ptr<Expression> b, Oid opfuncid, Oid inputcollid, int32 typmod, LogicalType ret_lt, TypeRegistry &reg)`: builds `CASE WHEN a = b THEN NULL ELSE a END`.
     - `ExpandScalarArrayOp(std::unique_ptr<Expression> lhs, std::vector<std::unique_ptr<BoundConstantExpression>> elems, bool use_or, const std::string &opname, Oid opfuncid, Oid inputcollid, TypeRegistry &reg)`: builds `OR`/`AND` conjunction.
   - When `ExpressionContainsSubquery` is true in `DistinctExpr` (non-native fallback), `NullIfExpr`, or `ScalarArrayOpExpr`:
     - Emit a `BoundFunctionExpression` with reserved internal name `"__deferred_distinct_from"`, `"__deferred_nullif"`, or `"__deferred_saop"` storing the operands + metadata (e.g., `opfuncid`, `inputcollid`, `typmod`, `use_or` packed as typed `BoundConstantExpression` child metadata or a small side struct/bind_data `KernelBindData` + `opname` in `function_name`).
     - Wait: encoding `opfuncid` (uint32), `inputcollid` (uint32), `typmod` (int32), `use_or` (bool) cleanly inside `KernelBindData` (`i32` / `i64` / `flags`) + `function_name` avoids extra maps and keeps `Copy()`/`Equals()`/`Hash()` self-contained!
     - Wait: what about `RewriteToProducedBinding` or `BindHaving` / `BindOrder`? Every clause in `QueryBinder` calls `PromoteScalarSubqueryExpression` BEFORE `RewriteToProducedBinding`! Wait — let's double check `BindProjection` at `query_binder.cpp:2438-2439`!
       Look at lines 2438-2439:
       ```cpp
       proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
       PromoteScalarSubqueryExpression(proj_expr, input, *this);
       ```
       Wait: if `NULLIF((SELECT ...), 1)` is in `SELECT` AND in `ORDER BY` or `GROUP BY` (e.g. `GROUP BY NULLIF((SELECT ...), 1)`), check the order!
       - In `BindAggregate` (`query_binder_agg_window.cpp:620`), `PromoteScalarSubqueryExpression` runs on `group_expr` BEFORE `RewriteToProducedBinding` is called in `BindProjection`.
       - In `BindProjection`, if `GROUP BY NULLIF((SELECT ...), 1)` was promoted to `JOIN_SINGLE` inside `BindAggregate`, `RewriteToProducedBinding` in `BindProjection` needs the expanded expression to match `agg->groups[idx]`! Wait: in `BindProjection` (`2438-2439`), `RewriteToProducedBinding` runs *before* `PromoteScalarSubqueryExpression`, whereas in `BindProjection`'s sort-junk (`2465-2466`), `PromoteScalarSubqueryExpression` runs *before* `RewriteToProducedBinding`!
       - Let's verify `BindHaving` too! Let's check every call site of `PromoteScalarSubqueryExpression` and `BindExpression`:
         - `BindWhere`: `BindFilterWithSubqueries` calls `PromoteScalarSubqueryExpression` on every conjunct.
         - `BindHaving`: check if `BindHaving` calls `BindFilterWithSubqueries` or `PromoteScalarSubqueryExpression`.
         - `BindJoin`: what if `JOIN ... ON NULLIF((SELECT ...), 1) = ...`? Wait: PG joins don't support correlated subqueries in JOIN ON unless handled, check `BindFromNode(JoinExpr)`.
         - `BindProjection`: if `proj_expr` has NO `BOUND_SUBQUERY` (only `__deferred_*`? No — `__deferred_*` is ONLY created when `ExpressionContainsSubquery` is true!). Still, if `BindProjection` has `GROUP BY NULLIF((SELECT ...), 1)` + `SELECT NULLIF((SELECT ...), 1)`, look at how `BindProjection` handles `SELECT (SELECT ...)` with `GROUP BY` today: `BindAggregate` handles `GROUP BY` subquery promotion and `RewriteToProducedBinding` matches `raw_group_keys` (`ExpressionSemanticKey` of the raw pre-promotion expression!). If `ExpressionSemanticKey` is deterministic on `__deferred_*`, `raw_group_keys` matches BEFORE promotion!
3. **`src/postgres/binding/query_binder.cpp`**
   - In `PromoteScalarSubqueryExpression`:
     - When visiting `BOUND_FUNCTION`, first promote all `children` recursively (which replaces any `BOUND_SUBQUERY` in `children` with `BoundColumnRefExpression` joined via `JOIN_SINGLE` / `JOIN_MARK`!).
     - Immediately after promoting `children`, if `fn->function_name` starts with `"__deferred_"`, expand `expression` in place using the corresponding `Expand*` helper!
4. **`src/postgres/binding/plan_capability_validator.cpp`**
   - In `ValidateExpression`: explicitly reject any `BoundFunctionExpression` whose `function_name` starts with `"__deferred_"` (ensuring no un-expanded marker ever reaches the translator!).

---

## 5. Parallelism, Memory & Spill Considerations

- Once expanded post-promotion, the plan contains standard `JOIN_SINGLE` / `JOIN_MARK` + `BoundCaseExpression` / `BoundConjunctionExpression` / `kInConstSet` + `kIsFalse`/`kIsNotFalse`, executing fully parallel across all workers with zero extra memory overhead.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT id, NULLIF((SELECT max(v) FROM r WHERE r.k = l.id), 10) FROM l ORDER BY id;` (`expect_yaap=True`)
- `SELECT id, NULLIF((SELECT max(v) FROM r WHERE r.k = l.id), NULL) FROM l ORDER BY id;` (`expect_yaap=True`)
- `SELECT id, (SELECT v FROM r WHERE r.k = l.id LIMIT 1) IS FALSE, (SELECT v FROM r WHERE r.k = l.id LIMIT 1) IS NOT FALSE FROM l ORDER BY id;` (covering true, false, NULL, 0 rows! `expect_yaap=True`)
- `SELECT id FROM l WHERE (SELECT v FROM r WHERE r.k = l.id LIMIT 1) IN (10, 20, NULL) ORDER BY id;` (`expect_yaap=True`)
- `SELECT id FROM l WHERE (SELECT v FROM r WHERE r.k = l.id LIMIT 1) <> ALL(ARRAY[10, 20]) ORDER BY id;` (`expect_yaap=True`)
- `SELECT id, (SELECT iv FROM r_iv WHERE r_iv.k = l.id LIMIT 1) IS DISTINCT FROM INTERVAL '1 day' FROM l ORDER BY id;` (host-adapter type `INTERVAL` with subquery! `expect_yaap=True`)
- `SELECT id, (SELECT s_utf8 FROM r_str WHERE r_str.k = l.id LIMIT 1) IS DISTINCT FROM l.s_utf8 FROM l ORDER BY id;` (on `test_utf8`, `expect_yaap=True`)
- Verify `tests/compat_bugfixes.py` (especially `test_bug2`, `test_bug3`, `test_bug15`, `test_bug26`) continues passing 100%!
