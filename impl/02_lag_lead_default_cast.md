# Item 02: Coerce `LAG` / `LEAD` 3rd Argument (Default Value)

**Report Reference**: §3.8 (`LAG`/`LEAD` default argument type or `DECIMAL` scale mismatch)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/plan_capability_validator.cpp:1008-1016`:
  ```cpp
  if (we.args.size() >= 3 && we.args[0] && we.args[2]) {
      const auto &a0 = we.args[0]->return_type;
      const auto &a2 = we.args[2]->return_type;
      if (a0.id != a2.id ||
          a0.physical_type != a2.physical_type ||
          (a0.id == LogicalTypeId::DECIMAL && a0.scale != a2.scale))
          return Reject("LAG/LEAD default expression type/scale must match value expression");
  }
  ```
- Why this occurs in real SQL:
  - PostgreSQL binds `LAG(numeric_col, 1, 0)` with `args[0]` as `DECIMAL(10, 2)` and `args[2]` as `INT4` or untyped `NUMERIC` constant `0` (`DECIMAL(18, 0)` because `BindConstDatum` sets scale from literal digits).
  - Or `LAG(int8_col, 1, 0)` where `0` is `INT4` (`int4` -> `int8` polymorphic `anycompatible` in PG parser may insert an implicit `int8(0)`, OR for `NUMERIC` PG does NOT rescale `0::numeric` to typmod `(10, 2)`!).
  - Untyped `NULL` literal (`LAG(price, 1, NULL)`) or `VARCHAR`/`BPCHAR` vs `TEXT` mismatch.
  - Because `PhysicalWindow` reads `wf.default_col_idx` directly into the output bank (`wf.out_storage_phys`) assuming identical physical bank and decimal scale as `wf.arg_col_idx`, mismatched `args[2]` was blocked in validator.

---

## 2. PostgreSQL Semantics & Edge Cases

1. PostgreSQL's `lag(anyelement, integer, anyelement)` and `lead(anyelement, integer, anyelement)` guarantee in parse analysis (`resolve_polymorphic_argtypes` / `coerce_type`) that `args[2]` is already coercible to `args[0]`'s type (same PG type OID after polymorphism resolution).
2. However, `DECIMAL` typmod `(precision, scale)` is **not** forced on `Const` / `FuncExpr` arguments by PG's parser: e.g., `LAG(col_10_2, 1, 0.5)` produces `args[0] = DECIMAL(10,2)` and `args[2] = DECIMAL(18,1)`. When `PhysicalWindow` emits `args[2]` for an out-of-bounds row, the output column has `scale = 2` (`arg_cs`'s scale), so `0.5` (scaled by $10^1 = 5$) would be read at scale `2` as `0.05` unless cast to `DECIMAL(..., 2)`!
3. Furthermore, if `args[0]` is `DECIMAL(25, 4)` (128-bit bank `INT128`) and `args[2]` is `0` (`INT64` bank `DECIMAL(18,0)`), `CastOrAdoptType(arg2, arg0->return_type, type_registry_)` promotes `arg2` to `DECIMAL(25, 4)` in the `INT128` bank (with `kCastIntToDec` / `kCastDecToDec` rescaling by $10^4$).
4. **Special NUMERIC values & Overflow**: `CastOrAdoptType` uses `FunctionBinder::MakeExplicitCast`, which invokes `kCastDecToDec` (handling `NaN`, `±Infinity`, rounding, and out-of-range checks per PG rules).
5. **Dual-Site Consistency (`BindWindow` vs `BindExpression(WindowFunc)`)**:
   - `QueryBinder::BindWindow` (`src/postgres/binding/query_binder_agg_window.cpp:1425-1433`) binds `wnode.args`.
   - `QueryBinder::BindExpression` (`src/postgres/binding/query_binder_expr.cpp:1496-1502`) binds `WindowFunc::args` so `BindProjection` can match its `ExpressionSemanticKey` against `WindowExprNode` output in `RewriteToProducedBinding`.
   - Both sites MUST coerce `args[2]` identically so `ExpressionSemanticKey` stays identical!

---

## 3. Architecture & Layer-Boundary Design

- All logic lives in `src/postgres/binding/` (`query_binder_agg_window.cpp`, `query_binder_expr.cpp`, `plan_capability_validator.cpp`). Zero changes needed in `src/core/`, `src/optimizer/`, or `src/executor/` unless `PhysicalWindow` needs to widen `args[0]` vs `args[2]` bank mismatch — actually if `CastOrAdoptType` coerces `args[2]` to `args[0]->return_type`, `args[2]`'s `LogicalType`, `PhysicalType`, AND `DECIMAL` `(precision, scale)` match `args[0]` identically!
- **Special Case Check**: What if `args[0]` is `DECIMAL(10, 2)` and `args[2]` is `10000000000000000000.5` (which doesn't fit `(10, 2)` precision, or requires `INT128` while `args[0]` is `INT64`)? Wait: in PostgreSQL, `LAG(col_numeric_10_2, 1, 99999999999999999999::numeric)` actually returns `99999999999999999999` **without** truncating/failing on `col`'s declared precision `(10,2)`, because PG's `lag` return typmod is `-1` (unconstrained `NUMERIC`)!
  - Let's check `yaap_opt_translator_nodes_scan_agg.cpp:2221`:
    ```cpp
    /* LAG, LEAD, MIN, MAX inherit argument schema */
    out_cs = effective_schema[desc.arg_col_idx];
    ```
  - And look at `ComputeWindowReturnType` (`query_binder_agg_window.cpp:546-550`): returns `args[0]->return_type`.
  - If `args[2]` is a constant/expression whose scale exceeds `args[0]`'s scale (e.g., `LAG(num_10_2, 1, 1.2345)` where `scale=4 > 2`), rescaling `args[2]` down to `scale=2` would round `1.2345` to `1.23`, whereas PG returns `1.2345`!
  - Wait: how should we handle `args[2]` having **larger** scale or wider precision than `args[0]`?
    - Check if `a0.id == DECIMAL && a2.id == DECIMAL`:
      - Compute unified decimal target type `Decimal(max(p0, p2, s_max + integer_digits), max(s0, s2))`! If `max_s > s0` or `p2 > 18` while `p0 <= 18`, cast **both** `args[0]` and `args[2]` (or only promote `args[2]` when `s2 <= s0 && p2 <= p0`!) to the unified `Decimal(38, max(s0, s2))`!
      - Even simpler:
        - If `a2.id == DECIMAL && a0.id == DECIMAL`:
          - Target scale `target_s = std::max(a0.scale, a2.scale)`.
          - Target prec `target_p = (a0.precision > 18 || a2.precision > 18 || target_s > 6) ? 38 : std::max(a0.precision, a2.precision)`.
          - Note: if `a2` is constant with small scale (99% case: `LAG(price_10_2, 1, 0)` or `LAG(price_10_2, 1, 1.5)`), `target_s == a0.scale` and `target_p == a0.precision`, so ONLY `args[2]` gets cast (`args[0]` is untouched, zero overhead!).
          - Only in the rare case `a2.scale > a0.scale` or `a2.precision > a0.precision` (e.g., `LAG(price_10_2, 1, 1.2345)`), we promote BOTH `args[0]` and `args[2]` to `LogicalType::Decimal(38, target_s)` (or keep `args[0]` promoted so `out_cs` automatically uses `(38, target_s)` and preserves all digits of BOTH `args[0]` and `args[2]`!).
    - And for non-`DECIMAL` types (e.g., `args[2]` is `INT4` / `NULL` / `UNKNOWN` and `args[0]` is `INT8` / `VARCHAR` / `BPCHAR`): `CastOrAdoptType(arg2, arg0->return_type, type_registry_)` handles it directly.
    - Check `BPCHAR` padding/trimming too: if `args[0]` is `CHAR(4)` and `args[2]` is `'x'` (`TEXT` or `CHAR(1)`), `CastOrAdoptType` converts `'x'` cleanly to `arg0->return_type` (`BPCHAR`), preserving exact PG comparison/output behavior!

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/binding/query_binder_internal.hpp`**
   - Declare a shared helper `CoerceLagLeadArgs(std::vector<std::unique_ptr<yaap::Expression>> &args, TypeRegistry &reg)` so `query_binder_agg_window.cpp` and `query_binder_expr.cpp` cannot drift out of sync:
     - If `args.size() < 3 || !args[0] || !args[2]`, return.
     - If both `args[0]->return_type` and `args[2]->return_type` are `DECIMAL`:
       - `const int8_t target_s = std::max(args[0]->return_type.scale, args[2]->return_type.scale);`
       - `const uint8_t target_p = (args[0]->return_type.precision > 18 || args[2]->return_type.precision > 18 || target_s > args[0]->return_type.scale) ? 38 : args[0]->return_type.precision;`
       - Wait: if `target_s == args[0]->return_type.scale && args[2]->return_type.precision <= args[0]->return_type.precision`, `target = args[0]->return_type`; else `target = LogicalType::Decimal(target_p, target_s)`.
       - Cast `args[0]` (if `args[0]->return_type != target`) and `args[2]` (if `args[2]->return_type != target`) via `CastOrAdoptType`.
     - Else if `args[2]->return_type != args[0]->return_type`:
       - `args[2] = CastOrAdoptType(std::move(args[2]), args[0]->return_type, reg);`
2. **`src/postgres/binding/query_binder_agg_window.cpp`**
   - Call `CoerceLagLeadArgs(wnode.args, type_registry_)` right after binding `window_func->args` inside `BindWindow` (before `ComputeWindowReturnType` and before the duplicate-window check!).
3. **`src/postgres/binding/query_binder_expr.cpp`**
   - Call `CoerceLagLeadArgs(children, type_registry_)` right after binding `window->args` inside `BindExpression(WindowFunc)` (before `ComputeWindowReturnType`).
4. **`src/postgres/binding/plan_capability_validator.cpp`**
   - Keep the defensive structural invariant at lines 1008-1016 (verifying `args[0]` and `args[2]` match in `id`, `physical_type`, and `DECIMAL` scale), which now passes automatically after `CoerceLagLeadArgs`. Also check whether `LAG`/`LEAD` with `args[2]` being a non-constant expression works in `physical_window.cpp` (`CopyRowValueToOutput` reads `wf.default_col_idx` from the row layout — let's verify in `physical_window.cpp` that `default_col_idx` copies string/wide/int64/double/null correctly!).

---

## 5. Parallelism, Memory & Spill Considerations

- Zero changes to DSA layout or parallel execution: `WindowOpBody` and `WindowFuncDesc::default_col_idx` already support arbitrary expressions in `args[2]` once projected into `TupleDataLayout`.
- Check `PhysicalWindow` in `src/executor/operators/sort_window/physical_window.cpp`: confirm `CopyRowValueToOutput(layout, wf.default_col_idx, rows[i], wf.out_storage_phys, wf.out_is_decimal != 0, out, i)` works when `args[0]` is `DECIMAL(18,2)` and `args[2]` was cast to `DECIMAL(18,2)` (or both widened to `DECIMAL(38,4)`), including when `default_col_idx` is NULL or `NaN`/`±Infinity`.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `LAG(num_10_2, 1, 0) OVER (ORDER BY id)` (`expect_yaap=True`)
- `LEAD(num_10_2, 1, 1.5) OVER (ORDER BY id)` (`expect_yaap=True`)
- `LAG(num_10_2, 1, 1.2345) OVER (ORDER BY id)` (default scale larger than column scale! `expect_yaap=True`)
- `LAG(num_30_4, 1, 0) OVER (ORDER BY id)` (wide 128-bit decimal + small int constant default! `expect_yaap=True`)
- `LAG(num_10_2, 1, 'NaN'::numeric) OVER (ORDER BY id)` and `LAG(num_10_2, 1, 'Infinity'::numeric)` (`expect_yaap=True`)
- `LAG(int8_col, 1, 0) OVER (PARTITION BY grp ORDER BY id)` (`expect_yaap=True`)
- `LAG(vchar_col, 1, 'fallback') OVER (ORDER BY id)` and `LAG(bpchar_col, 1, 'x')` (`expect_yaap=True`)
- `LAG(num_10_2, 2, other_int_col + 0.5) OVER (ORDER BY id)` (expression default! `expect_yaap=True`)
- `LAG(num_10_2, 1, NULL) OVER (ORDER BY id)` (`expect_yaap=True`)
- Verify across `workers=(1, 4)`.
