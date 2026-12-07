# Item 04: Runtime `SINGLE` Join Cardinality Enforcement & Removal of Static Proof

**Report Reference**: §3.1 (210-line static uniqueness proof for scalar subqueries `IsSingleJoinBuildUnique`)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/plan_capability_validator.cpp:259-480, 934-938`:
  - `StripSafeInjectiveCasts`, `TableScanHasUniqueIndexCoveringCols`, `SubtreeAtMostOneRow`, and `IsSingleJoinBuildUnique` statically prove whether the right side of a `JOIN_SINGLE` returns at most 1 row per outer row/key (via ungrouped agg, `LIMIT 1`, or unique index covering equality keys).
  - Any scalar subquery lacking such a static proof (e.g., `SELECT (SELECT r.v FROM r WHERE r.k = l.k)` without a unique index on `r.k`, or uncorrelated `SELECT (SELECT r.v FROM r WHERE r.k = 999)` without `LIMIT 1`) is rejected and falls back to PostgreSQL.
- Meanwhile, `yaap_opt_translator_nodes_join.cpp:278-281` lowers `JOIN_SINGLE` to either `LEFT` or `INNER` `PhysicalHashJoin` (or `PhysicalCrossProduct` when there are no equi-join keys), neither of which currently checks for `> 1` matching rows at runtime.

---

## 2. PostgreSQL Semantics & Edge Cases

For a scalar subquery (`EXPR_SUBLINK`) joined onto outer input `L`:
1. **0 matching rows for an outer row `l`**:
   - Outer row `l` MUST be preserved with `NULL` for the subquery column (`LEFT OUTER` semantics).
   - If outer `L` has `0` rows, result has `0` rows (even if inner `R` has `> 1` rows! PG evaluates uncorrelated/correlated scalar subqueries lazily per outer row — an outer table with 0 rows NEVER triggers `"more than one row returned by a subquery used as an expression"`).
2. **1 matching row for an outer row `l`**:
   - Emit `(l, r)` normally.
3. **> 1 matching rows for an outer row `l`**:
   - Raise PostgreSQL error:
     ```cpp
     ereport(ERROR,
             (errcode(ERRCODE_CARDINALITY_VIOLATION),
              errmsg("more than one row returned by a subquery used as an expression")));
     ```
   - Note: `JOIN_SINGLE` must check BOTH key equality AND any residual join filter before counting a match! If 2 build rows share the join key `k`, but only 1 (or 0) passes the residual condition `filter_program` (e.g. `r.k = l.k AND r.flag > 0`), there is NO cardinality violation!
4. **Spilled / Multi-Batch Hybrid Hash Join**:
   - In `PhysicalHashJoin`, a single probe chunk can be matched across multiple build batches of a spilled partition!
   - If probe row `i` matched in batch 0 (recording `probe_matched = true`), and matches AGAIN in batch 1 of the same partition, that IS `> 1` total match for probe row `i` and MUST raise `ERRCODE_CARDINALITY_VIOLATION`!
5. **Uncorrelated / Non-Equi Scalar Subqueries (`PhysicalCrossProduct`)**:
   - When `JOIN_SINGLE` has no equi-join keys (either uncorrelated `SELECT (SELECT v FROM r WHERE k = 5)` or correlated non-equi `SELECT (SELECT r.v FROM r WHERE r.k > l.k)`), `yaap_opt_translator_nodes_join.cpp` routes to `PhysicalCrossProduct`.
   - A post-`CrossProduct` `PhysicalFilter` CANNOT implement `JOIN_SINGLE`: if `r` has 0 matching rows for `l`, post-filter would drop `l` instead of emitting `(l, NULL)`! Therefore `PhysicalCrossProduct` itself must support:
     - `single_mode` (`bool`)
     - Optional residual `filter_program` (`filter_inputs`, `n_filter_inputs`, `filter_program`) when correlated non-equi conditions exist!
   - When `single_mode` is true and `in.logical_count() > 0`:
     - No residual filter:
       - `build_row_count == 0` -> emit every left row with NULL right columns.
       - `build_row_count == 1` -> emit every left row paired with that 1 right row.
       - `build_row_count > 1` -> raise `ERRCODE_CARDINALITY_VIOLATION`!
     - With residual filter:
       - For each left row `l`: iterate all build rows, evaluate `filter_program` for `(l, r)`, count matches. `0 -> emit NULL`, `1 -> emit match`, `>= 2 -> ERRCODE_CARDINALITY_VIOLATION`!

---

## 3. Architecture & Layer-Boundary Design

- `src/optimizer/`: No change (`PhysicalHashJoin` with `join_type = JOIN_SINGLE` already represents both hash and non-equi `SINGLE` joins before translation). Note: Verify `PhysicalPlanGenerator` / `JoinOrderOptimizer` never swap left and right inputs of a `JOIN_SINGLE` (`build_left` must stay `false` for `JOIN_SINGLE`, already enforced at `yaap_opt_translator_nodes_join.cpp:476` for `left_outer_single`, make it `single_join ? false : join.build_left`!).
- `src/executor/`:
  - Extend `HashJoinMatchMode` with `SINGLE = 10`.
  - Extend `CrossProductOpBody` with `bool single_mode` + optional residual filter fields (matching `HashJoinOpBody`!).
  - Keep all `PhysicalCrossProduct` / `PhysicalHashJoin` state in DSA POD descriptors.
- `src/postgres/`: Delete `StripSafeInjectiveCasts`, `TableScanHasUniqueIndexCoveringCols`, `SubtreeAtMostOneRow`, `IsSingleJoinBuildUnique` from `plan_capability_validator.cpp`, and remove the `JOIN_SINGLE` rejection at lines 934-938!

---

## 4. Concrete File-by-File Code Changes

1. **`src/executor/runtime/pipeline_descriptor.hpp`**
   - Add `SINGLE = 10` to `enum class HashJoinMatchMode : uint8_t`.
   - Update `CrossProductOpBody` to include:
     ```cpp
     bool                      single_mode;
     uint8_t                   _cp_pad[3];
     uint16_t                  n_filter_inputs;
     uint16_t                  _cp_pad2;
     dsa_pointer               filter_inputs;
     SerializedExprProgramDesc filter_program;
     ```
2. **`src/executor/operators/join/physical_hash_join_exec.cpp` & `physical_hash_join_fast_probe.cpp` & `physical_hash_join.cpp`**
   - Ensure `PhysicalHashJoin` disables `TryFastInnerJoinProbe` (`!HashJoinScansBuildResults` AND `join_mode != HashJoinMatchMode::SINGLE`) and disables `fast_batch_enabled` when `join_mode == HashJoinMatchMode::SINGLE` (so `SINGLE` runs cleanly through the general hash-probe loop without touching hot `INNER`/`LEFT` fast-probe paths!).
   - In `physical_hash_join_exec.cpp`:
     - Empty build table branch (lines 1445-1492): include `join_mode == HashJoinMatchMode::SINGLE` alongside `LEFT`, so empty build emits NULL-extended probe rows!
     - Probe loop (lines 1869-1979):
       - Track whether `probe_row_idx` has already matched (across current probe cursor AND across batches via `op_state.cursor.probe_matched` / partitioned probe state).
       - Wait — **check multi-batch partitioned probe** (`physical_hash_join_probe.cpp` / `physical_hash_join_exec.cpp`!): how does `PhysicalHashJoin` handle `LEFT` outer join across multiple batches of a partition when build rows exceed 1 batch? Let's inspect `physical_hash_join_probe.cpp` and `ProbeState`! If partitioned probe buffers unmatched probe rows per partition across batches (e.g., `probe_matched` bitmap in `PartitionProbeState` or per-chunk re-probe), `SINGLE` uses the exact same per-probe-row `matched` bitmap: if `matched[row]` is already set when a second match occurs, raise `ERRCODE_CARDINALITY_VIOLATION`!
       - Within the same probe cursor scan of a single build bucket chain (lines 1947-1977):
         ```cpp
         if (join_mode == HashJoinMatchMode::SINGLE && op_state.cursor.probe_matched) {
             ereport(ERROR,
                     (errcode(ERRCODE_CARDINALITY_VIOLATION),
                      errmsg("more than one row returned by a subquery used as an expression")));
         }
         ```
       - And when `probe_complete && !op_state.cursor.probe_matched && join_mode == HashJoinMatchMode::SINGLE`: emit the probe row with `nullptr` build row (same as `LEFT`!).
3. **`src/executor/operators/join/physical_cross_product.hpp` & `.cpp`**
   - Add `bool single_mode_`, `dsa_pointer filter_inputs_dp_`, `uint16_t n_filter_inputs_`, `SerializedExprProgramDesc filter_program_desc_`.
   - Reuse `EvaluateJoinFilter` (moving or sharing `EvaluateJoinFilter` from `physical_hash_join_internal.hpp` if needed) when `single_mode_ && filter_program_desc_.n_exprs > 0`.
   - In `PhysicalCrossProduct::Execute`:
     - When `single_mode_` is true and `in.logical_count() > 0`:
       - If no residual filter:
         - If `build_row_count > 1`: `ereport(ERROR, (errcode(ERRCODE_CARDINALITY_VIOLATION), errmsg("more than one row returned by a subquery used as an expression")));`
         - If `build_row_count == 0`: emit all `in` rows with NULL right columns via `CopyRowsByResolvedMappingBatch(..., nullptr, nullptr, ...)`, `return OperatorResultType::HAVE_MORE_OUTPUT;` (and next call returns `NEED_MORE_INPUT` via `current_input_drained`).
         - If `build_row_count == 1`: pair every `in` row with build row 0 (works identically to regular 1-row cross product!).
       - If residual filter is present:
         - For each `left_row` in `in` (tracking current `left_idx` + `right_idx` + `match_count_for_cur_left` in `CrossProductOperatorState` if output chunk fills at 2048 rows — actually in `SINGLE` mode each `left_row` emits AT MOST 1 output row, so `left_idx` advances 1-to-1 and fits in a single `out` chunk of `<= 2048` rows!):
           - Scan all build rows `r`: evaluate filter for `(left_row, r)`.
           - If matches >= 2 -> `ereport(ERROR, (errcode(ERRCODE_CARDINALITY_VIOLATION), ...))`.
           - After scanning all build rows for `left_row`: emit `(left_row, matched_build_row)` if 1 match, or `(left_row, NULL)` if 0 matches!
4. **`src/executor/translator/yaap_opt_translator_nodes_join.cpp`**
   - For `single_join`:
     - Never wrap non-equi `JOIN_SINGLE` in a post-`PhysicalCrossProduct` `PipelineFilter` — pass the residual filter directly into `PipelineCrossProduct(..., single_mode = true, filter_inputs, filter_program)`!
     - On hash join path: set `join_mode = HashJoinMatchMode::SINGLE` whenever `single_join` (with `build_left = false`).
5. **`src/postgres/binding/plan_capability_validator.cpp`**
   - Remove `StripSafeInjectiveCasts`, `TableScanHasUniqueIndexCoveringCols`, `SubtreeAtMostOneRow`, `IsSingleJoinBuildUnique` (lines 259-480), and the `else if (j.join_type == yaap::JOIN_SINGLE)` rejection at lines 934-938.
   - Check `IsHashJoinKeySupportedType` / residual expressions still run for `JOIN_SINGLE` (lines 904-920 already validate all `j.conditions`!).

---

## 5. Parallelism, Memory & Spill Considerations

- **Worker error propagation**: When any `bgworker` hits `ereport(ERROR, ERRCODE_CARDINALITY_VIOLATION)`, PG's `PipelineLeader` / DSM error queue propagates the SQLSTATE and error message back to the client cleanly, identical to standard PostgreSQL.
- **Spilled Hybrid Hash Join `SINGLE`**: Must check `physical_hash_join_probe.cpp` (`ProbeState::probe_matched` / `PartitionProbeState`) so a probe row matching in batch $k$ and again in batch $k+1$ of a spilled partition triggers `ERRCODE_CARDINALITY_VIOLATION` instead of emitting two rows!
- **Segmented `PhysicalCrossProduct`**: Supports both in-memory `TupleDataCollection` and `segment_backed` build sides when `single_mode_` is active.

---

## 6. Verification & Parity Test Plan

1. Update `tests/compat_bugfixes.py` `test_bug26`: flip `expect_yaap=True` for the uncorrelated zero-row and multi-row scalar subquery tests (`bug26_uncorr_scalar_zero_row_proj`, `coalesce`, `where_is_null`, `multirow_proj_error`, `multirow_where_eq_error`).
2. Add comprehensive tests in `tests/support_more_features.py`:
   - Correlated scalar subquery on non-unique table returning 0, 1, and >1 rows (verify `CARDINALITY_VIOLATION` SQLSTATE `21000`).
   - Correlated scalar subquery with residual predicate (`r.k = l.k AND r.v > 10`) where 2 rows match key `k` but only 1 (or 0) passes `r.v > 10` -> succeeds!
   - Non-equi correlated scalar subquery (`r.k > l.k`) returning 0, 1, >1 rows.
   - Empty outer table + multi-row uncorrelated scalar subquery (`SELECT (SELECT v FROM multi_r) FROM empty_l`) -> returns 0 rows, NO error!
   - Spilled `JOIN_SINGLE` under tight `pg_yaap.memory_limit = '64MB'` where duplicate match spans multiple build batches -> raises `21000` error cleanly.
   - All across `workers=(1, 4)`.
