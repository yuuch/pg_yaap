# Item 03: Collation-Aware String `MIN` / `MAX`

**Report Reference**: §3.3 (Non-default collation string `MIN` / `MAX` rejected fallback)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/plan_capability_validator.cpp:600-626` (`IsMinMaxSupportedType`):
  - For `VARCHAR` and `BPCHAR`, rejects any column whose `collation_tag` is not `0` and not equal to `PgDefaultCollationOid()` (unless the column is C-collation AND the database's default collation is also C-collation).
- `src/executor/row_store/tuple_data_ops_agg.cpp:96` (`CompareStringAgg`):
  - Hardcodes `PgEdgeCodec::CompareTextDefaultCollation(a, alen, b, blen)` which calls `varstr_cmp(..., DEFAULT_COLLATION_OID)`.
  - Meanwhile, window `MIN`/`MAX` (`physical_window.cpp` + `pipeline_descriptor.hpp:707`) ALREADY carries `WindowFuncDesc::arg_collation_oid` and compares per-argument collation! Only aggregate `MIN_STRING` / `MAX_STRING` in `TupleDataLayout` / `AggregateHashTable` / `PhysicalHashAggregate` / `PhysicalPerfectHashAggregate` lacked `collation_oid`.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Collation source for `MIN(expr)` / `MAX(expr)`**:
   - In PostgreSQL `Aggref`, `agg->inputcollid` is the authoritative collation used by the aggregate comparison function (e.g., `MIN(s COLLATE "C")` has `agg->inputcollid = C_COLLATION_OID`, while `MIN(s COLLATE "en_US.UTF-8")` has `inputcollid = en_US_UTF8_OID`).
   - Note: `Aggref` result collation (`agg->aggcollid`) and argument expression `collation_tag` usually match `inputcollid`, EXCEPT when `COLLATE` is applied to an expression inside a mixed-collation query — check `query_binder_expr.cpp:1415-1469`: `agg->inputcollid` should be preserved on `BoundAggregateExpression` (or on `children[0]->return_type.collation_tag`, e.g., when `CollateExpr` wraps `children[0]`, `CollateExpr` sets `collation_tag`). Wait: what if `MIN(a || b)` or `MIN(COALESCE(a, b))` gets its collation resolved by PG `assign_collations` onto `agg->inputcollid`? Storing `collation_tag` on `aggregate->bound_agg` (or taking `agg->inputcollid` when deterministic) guarantees 100% agreement with PostgreSQL!
2. **Non-deterministic collations**:
   - Must STILL be rejected! (Per `FALLBACK` §6.6 and Bug 19: `MIN(s COLLATE nd_ci)` on a non-deterministic ICU collation changes whether `'abc'` or `'ABC'` is returned depending on tuple order, or requires full ICU collation semantics beyond byte-eq). `t.SupportsByteHashEq()` is `false` for non-deterministic collations in `TypeBinder::ComputeStringCapabilities`.
3. **`BPCHAR` trailing-space trimming**:
   - `tuple_data_ops_agg.cpp:90-97` already trims trailing `' '` when `(agg.input_flags & kTdcColFlagTrimsTrailingSpaces) != 0` before comparing! Keep this trimming intact when passing `collation_oid` to `CompareTextCollation`.
   - Wait: verify how PG `bpchar_smaller` / `bpchar_larger` works under `"C"` vs `"en_US.UTF-8"` / `"en-US-x-icu"`: PG `bpchar` strips trailing spaces before `varstr_cmp(..., collation)` (or `btbpcharcmp` strips trailing spaces and compares with `collation`). Trimming trailing `' '` then calling `CompareTextCollation(..., collation_oid)` matches PG!
4. **C / POSIX / `pg_c_utf8` fast path**:
   - When `pg_yaap_compat_collation_is_c(coll_oid)` (or `!OidIsValid(coll_oid)` and default DB collation is C), `std::memcmp` of `min(alen, blen)` bytes + length comparison is exact and avoids `varstr_cmp` overhead.

---

## 3. Architecture & Layer-Boundary Design

- `src/core/`: no changes (`LogicalType::collation_tag` and `kCapByteHashEq` already model collation tags cleanly without PG headers). Note: `BoundAggregateFunction` in `src/core/functions/aggregate_function.hpp` is PG-free; we don't even need PG `Oid` in `src/core/` — either pass `uint32_t collation_tag` from `agg_expr.children[0]->return_type.collation_tag` (and/or `agg_expr.return_type.collation_tag` normalized via `NormalizeSortCollationOid` in `src/executor/translator/`!) directly into `TdcAggregateDesc`.
  - Wait: double-check `query_binder_expr.cpp:1415-1419`:
    `ret_lt` uses `agg->aggcollid`. Does `agg->aggcollid` ALWAYS equal `agg->inputcollid` for `MIN`/`MAX` on `TEXT`/`VARCHAR`/`BPCHAR`? Yes, PG's `min`/`max` polymorphic return type is `anyarray`/`anyelement`, so `assign_query_collations` sets `agg->aggcollid = agg->inputcollid`! To be doubly safe, in `query_binder_expr.cpp:1415`, if `OidIsValid(agg->inputcollid)` and `ret_lt.IsStringLike()`, ensure `ret_lt.collation_tag` reflects `agg->inputcollid` (and `ComputeStringCapabilities(agg->inputcollid)`!).
- `src/postgres/`: `PgEdgeCodec::CompareTextCollation(const char *a, uint32_t alen, const char *b, uint32_t blen, Oid collation_oid)` encapsulates PG's `varstr_cmp` and C-collation fast path.
- `src/executor/`: `TdcAggregateDesc` carries `Oid collation_oid` (trivially copyable POD in DSA!).

---

## 4. Concrete File-by-File Code Changes

1. **`src/postgres/types/pg_edge_codec.hpp` & `.cpp`**
   - Add `static int CompareTextCollation(const char *a, uint32_t alen, const char *b, uint32_t blen, Oid collation_oid);`
   - Implementation:
     ```cpp
     const char *sa = a != nullptr ? a : "";
     const char *sb = b != nullptr ? b : "";
     const Oid eff = OidIsValid(collation_oid) ? collation_oid : DEFAULT_COLLATION_OID;
     if (pg_yaap_compat_collation_is_c(eff)) {
         const uint32_t min_len = alen < blen ? alen : blen;
         const int c = (min_len > 0) ? std::memcmp(sa, sb, min_len) : 0;
         if (c != 0) return c;
         return (alen < blen) ? -1 : (alen > blen ? 1 : 0);
     }
     return varstr_cmp(const_cast<char *>(sa), static_cast<int>(alen),
                       const_cast<char *>(sb), static_cast<int>(blen), eff);
     ```
2. **`src/executor/row_store/tuple_data_layout.hpp` & `.cpp`**
   - In `TdcAggregateDesc`: replace `Oid pg_agg_oid` or add `Oid collation_oid;` alongside `Oid pg_agg_oid;` (check padding bytes — currently `uint8_t _pad` precedes `Oid pg_agg_oid`, so adding `Oid collation_oid` adds 4 bytes cleanly while preserving 8-byte alignment if `uint32_t _pad2` or reordering fields keeps `static_assert(std::is_trivially_copyable_v<TdcAggregateDesc>)`).
   - Add optional `Oid collation_oid = InvalidOid` parameter to `TupleDataLayoutAppendAggregate(...)` and assign `agg.collation_oid = collation_oid;`.
3. **`src/executor/row_store/tuple_data_ops_agg.cpp`**
   - Update `CompareStringAgg(const char *a, uint32_t alen, const char *b, uint32_t blen, bool trim_spaces, Oid collation_oid)` to call `PgEdgeCodec::CompareTextCollation(a, alen, b, blen, collation_oid)`.
   - Update `UpdateStringMinMaxAgg` signature to accept `Oid collation_oid` and pass `agg.collation_oid` at ALL call sites (both `UpdateAggregates` and `CombineAggregates`, including any batch update paths).
4. **`src/executor/translator/yaap_opt_translator_nodes_scan_agg.cpp`** (and check any other callers of `TupleDataLayoutAppendAggregate`)
   - In aggregate translation where `TdcAggKind::MIN_STRING` / `TdcAggKind::MAX_STRING` is appended:
     - Compute `Oid coll_oid = NormalizeSortCollationOid(agg_expr.return_type, arg_lt);` (check `yaap_opt_translator_common.cpp` for `NormalizeSortCollationOid` — it already handles `collation_tag == 0` -> `DEFAULT_COLLATION_OID` and `InvalidOid` for C collation!).
     - Pass `coll_oid` into `TupleDataLayoutAppendAggregate(...)`.
   - Note: Also check `PhysicalPerfectHashAggregate` — does it support `MIN_STRING`/`MAX_STRING`? Let's verify all callers of `TupleDataLayoutAppendAggregate` via `rg` during implementation so none are missed!
5. **`src/postgres/binding/query_binder_expr.cpp` (`Aggref`, lines 1415-1419)**
   - Ensure for `MIN`/`MAX` (or string-typed `Aggref`), `ret_lt` uses `Oid eff_coll = OidIsValid(agg->inputcollid) ? agg->inputcollid : agg->aggcollid;` so an explicit `COLLATE` on an aggregate argument is always captured in `ret_lt.collation_tag` and `SupportsByteHashEq()`.
6. **`src/postgres/binding/plan_capability_validator.cpp` (`IsMinMaxSupportedType`, lines 600-626)**
   - Simplify `if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR)` to:
     ```cpp
     if (t.id == LogicalTypeId::VARCHAR || t.id == LogicalTypeId::BPCHAR)
         return t.SupportsByteHashEq();
     ```
   - Also verify `ValidateHashAggregate`: does `MIN`/`MAX` check `SupportsByteHashEq()` / `IsMinMaxSupportedType`? Yes, line 828 calls `IsMinMaxSupportedType(ba.children[0]->return_type)`. Wait: check BOTH `ba.children[0]->return_type` AND `ba.return_type`! If someone writes `MIN(s COLLATE "C")` vs `MIN(s) COLLATE "C"` (outer collate vs inner collate), PG resolves `agg->inputcollid` to `"C"` only when inside `MIN(s COLLATE "C")`; checking `ba.children[0]->return_type` (or using `agg->inputcollid` on both) ensures `IsMinMaxSupportedType` never disagrees with the executor!

---

## 5. Parallelism, Memory & Spill Considerations

- Both `Update` (worker-local / shared hash table) AND `Combine` (cross-worker merge across spilled/partitioned hash aggregate states) call `UpdateStringMinMaxAgg` using `TdcAggregateDesc::collation_oid` stored inside DSA `TupleDataLayout`. Therefore all parallel workers and spilled hash aggregate partitions use the exact same collation OID.

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py` (running against BOTH the default `C` database AND `test_utf8` with `LC_COLLATE = 'en_US.UTF-8'`):
- On `test_utf8` (`en_US.UTF-8` default locale):
  - `SELECT MIN(s COLLATE "C"), MAX(s COLLATE "C") FROM t;` with `('ab', 'AbC', 'Za', '  ab  ')` (`expect_yaap=True`, 1 & 4 workers) — verify `'AbC'` (byte order) vs `'ab'` (en_US order)!
  - `SELECT grp, MIN(s COLLATE "POSIX"), MAX(s COLLATE "pg_c_utf8") FROM t GROUP BY grp;` (`expect_yaap=True`)
  - `SELECT grp, MIN(s COLLATE "en-US-x-icu"), MAX(s COLLATE "en-US-x-icu") FROM t GROUP BY grp;` (`expect_yaap=True` on ICU PG build)
  - `SELECT MIN(bp COLLATE "C"), MAX(bp COLLATE "C") FROM t_bpchar;` (with trailing spaces, grouped + ungrouped, `expect_yaap=True`)
  - Negative parity check: `MIN(s COLLATE nd_ci)` on non-deterministic ICU collation still falls back cleanly (`expect_yaap=False`).
- Also run `MIN(s COLLATE "en_US.UTF-8")` inside the `C`-locale `postgres` DB!
