# Item 13: Partitioned Tables & Parallel Multi-Partition Scan

**Report Reference**: §4.2 (Partitioned parent table and inherited table parallel scan)

---

## 1. Background & Fallback Site(s)

- `src/postgres/binding/query_binder.cpp:1993-2003`:
  - `if (rel->rd_rel->relkind != RELKIND_RELATION && rel->rd_rel->relkind != RELKIND_MATVIEW) throw ...;` (`RELKIND_PARTITIONED_TABLE` fails right at line 1993!)
  - `if (rte->inh && rel->rd_rel->relhassubclass) throw yaap::UnsupportedQueryException("Unsupported inherited or partitioned parent relation");`
- In real analytical PostgreSQL databases, large fact tables are almost always declared as `PARTITION BY RANGE / LIST / HASH`. Currently any query touching a partitioned parent table falls back entirely to PostgreSQL.

---

## 2. PostgreSQL Semantics & Edge Cases

1. **Partitioned Table vs Legacy Inheritance**:
   - **Declarative Partitioned Tables (`RELKIND_PARTITIONED_TABLE`)**: Every leaf partition (`find_all_inheritors(rte->relid, AccessShareLock, NULL)`) has the **same logical schema** (column names and types match the parent, EXCEPT:
     - Physical `attnum` may differ across leaf partitions when partitions were created separately and attached via `ATTACH PARTITION`, or when `DROP COLUMN` happened before attaching!
     - `attisdropped` positions can differ per partition!
     - Column types / collations / typmods match, though `pg_attribute` `attlen`/`attbyval` match logically while `attnum` must be mapped by **`attname`**!).
   - **Sub-partitioning (multi-level partitions)**: `find_all_inheritors` recursively returns ALL descendants (including intermediate `RELKIND_PARTITIONED_TABLE` nodes) — filter to leaf `RELKIND_RELATION` (and validate `relam == HEAP_TABLE_AM_OID`, `relpersistence != RELPERSISTENCE_TEMP` unless leader-only, no non-heap / FDW leaf partitions! If *any* leaf partition is an FDW/non-heap table, fall back cleanly!).
   - **Empty partitioned table (0 leaf partitions, or all partitions pruned by `WHERE`)**: Must return 0 rows cleanly (e.g., lower to `LogicalEmptyResult` / `PhysicalDummyScan` with filter `false` or 0-block `PhysicalSeqScan`).
2. **Static Partition Pruning**:
   - During logical optimization (or binding via PG's `partprune.c` / `LogicalOptimizer` after `FilterPushdown`):
     - If `WHERE` filters reference partition key columns vs constants (e.g., `dt >= '2026-01-01' AND dt < '2026-02-01'`, `region = 'US'`, `id IN (1, 5)`), pruning eliminates irrelevant leaf partitions *before* scan tasks are scheduled!
     - Can leverage PG's own `PartitionPruneInfo` / `gen_partprune_steps` + `prune_append_rel_partitions`, OR evaluate partition bounds (`PartitionBoundInfo`) against pushed-down `PhysicalTableScan::filters`!
3. **`ONLY parent` vs `parent`**:
   - If `rte->inh == false` (`FROM ONLY partitioned_parent`), PG returns 0 rows (`RELKIND_PARTITIONED_TABLE` stores no tuples directly).
   - Legacy inheritance (`RELKIND_RELATION` with `relhassubclass == true`): child tables may have *additional* trailing columns or constraints; mapping columns by `attname` works for legacy inheritance too (if all non-dropped children are Heap tables)!
4. **Permissions & Plan Invalidation**:
   - `RecordReferencedRelid` for EVERY leaf partition OID AND the parent `relid` so `ALTER TABLE ... ATTACH/DETACH PARTITION` or `DROP TABLE` invalidates cached `PlannedStmt`s cleanly via `result->relationOids` / `result->invalItems`!
5. **`VIRTUAL` generated columns on partitioned tables**:
   - Combine cleanly with Item 12 (expand virtual columns against parent `Relation` before column remapping).

---

## 3. Architecture & Layer-Boundary Design

Two clean options exist (`UNION ALL` expansion in `QueryBinder` vs Multi-Relid `PhysicalSeqScan`):
- **Recommended: Multi-Relid `PhysicalSeqScan` (plus `UNION ALL` / `LogicalGet` multi-partition metadata)**
  - Why Multi-Relid `PhysicalSeqScan` is superior to expanding into a tree of binary `UNION ALL` nodes:
    1. A table with 100 or 1,000 daily partitions turned into a 1,000-node binary `LogicalSetOperation(UNION ALL)` tree explodes DP join ordering, filter pushdown, CSE, and pipeline count!
    2. A single `LogicalGet` / `PhysicalTableScan` holding a `std::vector<PartitionLeafSpec>` (each with `{relid, per-parent-col-index -> child-1-based-attno, estimated_cardinality}`) keeps the entire optimizer tree **1 scan node** (`TABLE_SCAN`), preserving DP join ordering, single-pipeline scan fusion, runtime bloom filters, and `SeqScan` morsel parallelism across partitions!
- **Layer responsibilities**:
  - `src/optimizer/`: Extend `LogicalGet` / `PhysicalTableScan` with optional `struct PartitionTarget { unsigned int relid; std::vector<int16_t> parent_to_leaf_attno; size_t estimated_rows; }; std::vector<PartitionTarget> partitions;`. Pure PG-free POD/vector!
  - `src/postgres/binding/query_binder.cpp`:
    - When `rte->rtekind == RTE_RELATION` and `rel->rd_rel->relkind == RELKIND_PARTITIONED_TABLE` (or `rte->inh && rel->rd_rel->relhassubclass`):
      - Enumerate leaf partitions via `find_all_inheritors`, open each leaf, verify `relkind == RELKIND_RELATION`, `relam == HEAP_TABLE_AM_OID`, no RLS (`rel->rd_rel->relrowsecurity`), map each parent non-dropped attribute `attname` to leaf `attnum` (reject if missing/type mismatch), populate `get->partitions`, record all `relid`s in `referenced_relids_`, and sum cardinalities!
  - `src/postgres/binding/optimizer_plan_bundle.cpp` / `plan_capability_validator.cpp`:
    - Validate every leaf partition in `scan.partitions` (and run optional static partition pruning on `scan.filters` against parent `RelationGetPartitionDesc(rel)` before execution!).
  - `src/executor/operators/scan/physical_seq_scan.hpp` & `.cpp`:
    - Extend `SeqScanOpBody` to accept a DSA array of `SeqScanPartitionDesc` (`Oid relid; BlockNumber nblocks; uint32_t block_offset; dsa_pointer attno_map;` — each leaf partition gets its own `nblocks` range inside the global atomic block cursor `[0, total_blocks)`!).
    - Worker task maps `global_block_idx` -> `(partition_idx, local_block_idx)` via binary search (`std::upper_bound`), opens `partition[p].relid`, compiles/caches a per-partition deform JIT (or generic deform) using that partition's `TupleDesc` + `attno_map`, and scans seamlessly!

---

## 4. Concrete File-by-File Code Changes

1. **`src/optimizer/logical_operator.hpp` & `src/optimizer/physical/physical_plan.hpp`**
   - Add `PartitionLeafSpec` (`unsigned int relid`, `std::vector<int16_t> attno_map`, `size_t estimated_cardinality`) on `LogicalGet` and `PhysicalTableScan`.
2. **`src/postgres/binding/query_binder.cpp` & `optimizer_plan_bundle.cpp` & `plan_capability_validator.cpp`**
   - Enumerate leaf heap partitions, build parent-column -> leaf `attno` mapping by `attname`, reject non-heap/FDW/RLS/temp-mixed leaves cleanly (or set `uses_temp_table_` if all/any temp), record all partition OIDs for plan invalidation.
   - Add `PrunePartitionedScans` helper using PG `PartitionPrune` or bound-constant filter matching against `PartitionDesc` (`Range`/`List`/`Hash`) on pushed `PhysicalTableScan::filters` before building pipeline descriptors!
3. **`src/executor/runtime/pipeline_descriptor.hpp` & `.cpp`**
   - Extend `SeqScanOpBody` with `dsa_pointer partitions; uint32_t n_partitions;`.
   - `SeqScanPartitionDesc`: `{ Oid relid; uint32_t nblocks; uint32_t cumulative_end_block; dsa_pointer col_attnos; /* int16_t[n_projected_cols] */ }`.
4. **`src/executor/translator/yaap_opt_translator_nodes_scan_agg.cpp`**
   - When `scan.partitions` is non-empty (0 partitions -> build 0-block `SeqScan`; `>= 1` partitions -> populate `SeqScanPartitionDesc[]` in DSA with each partition's `RelationGetNumberOfBlocks` and remapped `attno`s).
5. **`src/executor/operators/scan/physical_seq_scan.hpp` & `.cpp` & `physical_seq_scan_read_stream.cpp`**
   - Replace single `relid` / single `ReadStream` assumption with `PartitionScanCursor`:
     - Total work = sum of `nblocks` across all surviving partitions.
     - Atomic morsel claims `[block_start, block_end)` within a single partition at a time (clamp `morsel_end` to `partition.cumulative_end_block` so every morsel maps to 1 relation!).
     - Cache per-partition `Relation`, `TupleDesc`, and `DeformPlan` / JIT function inside `SeqScanOperatorState` (keyed by `partition_idx`) so workers never recompile JIT per morsel!

---

## 5. Parallelism, Memory & Spill Considerations

- All surviving partitions share the single atomic morsel queue — e.g., 100 partitions × 4 workers achieves near-perfect load balance even across skewed partition sizes!
- Zero extra intermediate `UNION ALL` memory or extra pipeline stages; runtime Bloom filters pushed from `HashJoin` apply uniformly to every partition!
- Per-partition LLVM deform functions are cached per query/process via existing JIT context cache (`(relid, tupdesc_hash)`).

---

## 6. Verification & Parity Test Plan

Add tests in `tests/support_more_features.py`:
- `RANGE`, `LIST`, and `HASH` partitioned tables (including multi-level sub-partitioning!).
- Partition created separately and attached via `ATTACH PARTITION` after `DROP COLUMN` on parent/child (different physical `attnum` ordering!).
- Empty partitioned table (0 partitions) and all-pruned `WHERE` returning 0 rows.
- Partition pruning check (`WHERE part_key = ...`) + `JOIN` + `HASH_GROUP_BY` + `WINDOW` + `ORDER BY LIMIT`.
- Negative parity check: partitioned table with 1 `file_fdw` / non-heap leaf or RLS enabled on a leaf partition cleanly falls back to PG (`expect_yaap=False`).
- Across `workers=(1, 4)` and `jit_deform=(True, False)`.
