# Item 07: Window Functions with `FILTER (WHERE ...)`

**Report Reference**: §3.6 (Window aggregate `FILTER (WHERE ...)` clause)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder_expr.cpp:1484-1486`:
  ```cpp
  if (window->aggfilter != nullptr)
      throw yaap::UnsupportedQueryException(
          "Unsupported query shape: window function with FILTER clause: " + fname);
  ```
- Meanwhile, `query_binder_agg_window.cpp:1398-1461` creates `LogicalWindow` / `WindowExprNode` without binding `window_func->aggfilter`, and `WindowFuncDesc` (`pipeline_descriptor.hpp:684-709`) has no `filter_col_idx`.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Allowed window functions with `FILTER`**:
   - In PostgreSQL, `FILTER (WHERE ...)` is only valid on **aggregate** functions used as window functions (`SUM`, `COUNT`, `AVG`, `MIN`, `MAX`), NOT on pure window ranking/value functions (`ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`, `LEAD`, `FIRST_VALUE`, `LAST_VALUE`, etc. — PG parser rejects those at SQL parse time).
2. **Filter predicate truth value**:
   - Rows in the frame where `filter_expr` evaluates to `true` (non-NULL and `!= 0`) are included; rows where `filter_expr` evaluates to `false` or `NULL` are excluded!
3. **Empty / all-filtered-out frame results**:
   - `COUNT(*) FILTER (WHERE cond)` and `COUNT(x) FILTER (WHERE cond)`: return **`0`** (non-NULL `int64`) when 0 rows in the frame pass the filter!
   - `SUM(x) FILTER (WHERE cond)`, `AVG(x) FILTER (WHERE cond)`, `MIN(x) FILTER (WHERE cond)`, `MAX(x) FILTER (WHERE cond)`: return **`NULL`** when 0 rows in the frame pass the filter!
4. **Deduplication inside `LogicalWindow`**:
   - Two expressions in the same `SELECT` such as `SUM(x) FILTER (WHERE a > 0) OVER (ORDER BY id)` and `SUM(x) FILTER (WHERE b > 0) OVER (ORDER BY id)` share the same function name, `winref`, and `args`, differing ONLY in `aggfilter`!
   - Both `BindExpression(WindowFunc)` (or `RewriteToProducedBinding`) AND `BindWindow` deduplication (`query_binder_agg_window.cpp:1436-1456`) MUST include `aggfilter` in the identity comparison, otherwise the second expression silently binds to the first!
5. **Subqueries / expressions inside `FILTER (WHERE ...)`**:
   - E.g. `SUM(x) FILTER (WHERE x > (SELECT avg(y) FROM u)) OVER ()`: `PromoteScalarSubqueryExpression` + `RewriteToProducedBinding` must run on `filter_expr` just like on `args`!
6. **Interaction with `DECIMAL` specials (`NaN`, `±Infinity`) and `COUNT(*)`**:
   - Filtered-out rows containing `NaN` or `±Infinity` MUST NOT taint `SUM`/`AVG`/`MIN`/`MAX`! Only rows passing `RowPassesWindowFilter` enter `fold_one`.
   - `COUNT(*) FILTER (WHERE cond)` has `arg_col_idx == UINT16_MAX`, so `filter_col_idx` is checked independently of `arg_col_idx`.

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`:
  - Add `std::unique_ptr<Expression> filter_expr;` on `WindowExprNode` (`logical_operator.hpp`), `Expression* filter_expr = nullptr;` on `PhysicalWindowExpr` (`physical_plan.hpp`).
  - Update `Expression` rewriting / cloning / column-pruning / decorrelation (`physical_plan_generator.cpp`, `remove_unused_columns.cpp`, `filter_pushdown.cpp`, `decorrelate_dependent_join.cpp`, `common_subplan_elimination.cpp`) so `filter_expr` is treated uniformly alongside `args`.
- `src/postgres/`:
  - Bind `window_func->aggfilter` in BOTH `BindWindow` (`query_binder_agg_window.cpp`) and `BindExpression(WindowFunc)` (`query_binder_expr.cpp`) so `ExpressionSemanticKey` of `BoundFunctionExpression` matches `WindowExprNode` uniquely!
  - Collect plan dependencies on `we.filter_expr` in `optimizer_plan_bundle.cpp` and validate `we.filter_expr` (must be boolean) in `plan_capability_validator.cpp`.
- `src/executor/`:
  - Add `uint16_t filter_col_idx` (`UINT16_MAX` when absent) to `WindowFuncDesc` (`pipeline_descriptor.hpp`).
  - In `yaap_opt_translator_nodes_scan_agg.cpp` (`TranslateWindowNode`), include `wexpr.filter_expr` in `child_required` and `ensure_expr_in_layout(we.filter_expr, desc.filter_col_idx)`.
  - In `physical_window.cpp`, check `RowPassesWindowFilter(layout, wf, rows[k])` inside BOTH the running-prefix fast path AND the general sliding frame path (`eval_range`), AND the upcoming `RANGE` offset path (Item 08).

---

## 4. Concrete File-by-File Code Changes

1. **`src/optimizer/logical_operator.hpp` & `src/optimizer/physical/physical_plan.hpp`**
   - `WindowExprNode`: add `std::unique_ptr<Expression> filter_expr;`.
   - `PhysicalWindowExpr`: add `Expression *filter_expr = nullptr;`.
2. **`src/optimizer/physical/physical_plan_generator.cpp` & optimizer rules**
   - `rg -n "window_exprs" src/optimizer/` and update all loops over `we.args` (`remove_unused_columns.cpp`, `decorrelate_dependent_join.cpp`, `filter_pushdown.cpp`, `physical_plan_generator.cpp`, `common_subplan_elimination.cpp`, `yaap_opt_plan_printer.cpp`) to also visit/rewrite/clone `we.filter_expr`!
   - Also check `decorrelate_dependent_join.cpp`: when decorrelating a `LogicalWindow` (Bug 25), `we.filter_expr` is preserved alongside `we.args` (and any correlated column inside `filter_expr` is already collected via `CollectCorrelatedColumnsFromPlan`).
3. **`src/postgres/binding/query_binder_expr.cpp` (`WindowFunc`, lines 1472-1513)**
   - Allow `window->aggfilter != nullptr` when `kind` is `SUM`, `COUNT`, `COUNT_STAR`, `AVG`, `MIN`, `MAX`.
   - Note how `BindProjection` matches a `WindowFunc` to `LogicalWindow` output: inspect `ExpressionSemanticKey` in `query_binder.cpp`! Let's make sure when `window->aggfilter != nullptr`, we bind `aggfilter` and append it to `fn` (or store a dedicated marker / extra child? Careful: `fn->children` has `args`; if we append `aggfilter` into `fn->children` ONLY for `ExpressionSemanticKey` or add `std::unique_ptr<Expression> window_filter;` or check how `ExpressionSemanticKey` encodes `BoundFunctionExpression`!). Adding `std::unique_ptr<Expression> filter_expr;` on `BoundFunctionExpression` (or checking `RewriteToProducedBinding` for `LogicalWindow`) is super clean — wait: let's check `query_binder.cpp:1200-1260` to see EXACTLY how `RewriteToProducedBinding` matches `LogicalWindow` expressions!
4. **`src/postgres/binding/query_binder_agg_window.cpp` (`BindWindow`)**
   - Bind `window_func->aggfilter`, call `PromoteScalarSubqueryExpression` and `RewriteToProducedBinding`, store in `wnode.filter_expr`.
   - Update duplicate check at lines 1437-1454 to compare `filter_expr` semantic keys too (two identical calls with differing filters must NOT deduplicate!).
5. **`src/postgres/binding/plan_capability_validator.cpp` & `optimizer_plan_bundle.cpp`**
   - In `ValidateNode(WINDOW)`: if `we.filter_expr != nullptr`, check `we.kind` is an aggregate window kind (`SUM`, `COUNT`, `AVG`, `MIN`, `MAX`) and validate `we.filter_expr` via `ValidateExpression`.
   - In `CollectOptimizerPlanDeps(WINDOW)`: call `CollectExprPlanDeps(we.filter_expr, bundle)`.
6. **`src/executor/runtime/pipeline_descriptor.hpp` & `src/executor/translator/yaap_opt_translator_nodes_scan_agg.cpp`**
   - Add `uint16_t filter_col_idx;` (`UINT16_MAX` default) to `WindowFuncDesc` (ensure alignment/padding stays clean).
   - In `TranslateWindowNode`: collect `wexpr.filter_expr` into `child_required`, and call `ensure_expr_in_layout(we.filter_expr, desc.filter_col_idx)`.
7. **`src/executor/operators/sort_window/physical_window.cpp`**
   - Add helper:
     ```cpp
     static inline bool
     RowPassesWindowFilter(const TupleDataLayout *layout,
                           const WindowFuncDesc &wf,
                           const uint8_t *row) noexcept
     {
         if (wf.filter_col_idx == UINT16_MAX)
             return true;
         if (TupleDataLayoutColumnIsNull(layout, row, wf.filter_col_idx))
             return false;
         const TdcColumnDesc &fc = layout->columns[wf.filter_col_idx];
         uint8_t b = 0;
         std::memcpy(&b, row + fc.offset, sizeof(b));
         return b != 0;
     }
     ```
   - Call `if (!RowPassesWindowFilter(layout, wf, rows[k])) return;` at the top of `fold_one(k)` in BOTH the running-prefix fast path AND the general sliding frame path `eval_range`!
   - Double check `COUNT(arg)` when `arg_col_idx != UINT16_MAX` AND `filter_col_idx != UINT16_MAX`: both `!RowPassesWindowFilter` AND `arg is null` must skip incrementing `cnt`.

---

## 5. Parallelism, Memory & Spill Considerations

- Filter column is computed once in the pre-window `PipelineProjection` and materialized as an ordinary `UINT8` boolean column in `PhysicalWindow`'s input `TupleDataLayout` (with NULL bitmap). All partition execution across workers and spilled segments works identically with no additional per-partition state.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `SELECT id, SUM(v) FILTER (WHERE flag) OVER (ORDER BY id), SUM(v) FILTER (WHERE NOT flag) OVER (ORDER BY id) FROM t ORDER BY id;` (`expect_yaap=True`)
- `SELECT id, COUNT(*) FILTER (WHERE v > 10) OVER (PARTITION BY grp), COUNT(v) FILTER (WHERE flag IS TRUE) OVER (PARTITION BY grp ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) FROM t;` (`expect_yaap=True`)
- All-filtered-out partition/frame: `COUNT(*) FILTER (WHERE false) OVER (...)` returns `0`, `SUM/AVG/MIN/MAX` return `NULL` (`expect_yaap=True`).
- `FILTER` with NULL predicate column (`WHERE nullable_bool` -> NULL rows excluded!) (`expect_yaap=True`).
- `DECIMAL` special values (`NaN`/`±Infinity`) in filtered-out rows vs kept rows (`expect_yaap=True`).
- `FILTER (WHERE x > (SELECT avg(y) FROM u))` (subquery inside window `FILTER`, `expect_yaap=True`).
- Duplicate-check test: two window calls in one `SELECT` differing ONLY in `FILTER` clause (`expect_yaap=True`).
- Across `workers=(1, 4)`.
