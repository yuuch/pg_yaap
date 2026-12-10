# Compile-Time Physical Plan Lowering (`CompiledPhysicalPlan`)

> **Implementation status:** This design is implemented on the current codebase (`src/executor/compiler/`, `FrozenCompiledPlan`, `RelSlice<T>`, `SharedChannelState`, and plan-time compilation in `planner_hook`). Executor-layer operator classes formerly named `pipeline::PhysicalOperator` (`src/executor/runtime/physical_operator.hpp`) have since been renamed to `pipeline::ExecOperator` (`src/executor/runtime/exec_operator.hpp`) to distinguish them cleanly from optimizer-layer `yaap::PhysicalOperator`.

## 1. Background & Problem Statement

Prior to this refactoring, `pg_yaap` incurred a **five-stage plan representation and serialization tax** across planning and execution—even on repeated `EXECUTE` invocations of a cached `PREPARE` generic plan:

1. **`yaap::LogicalOperator`** (`planner_hook` -> `TryBuildOptimizerPlanCpp`): Algebraic normalization, decorrelation, predicate pushdown, DP join ordering, eager aggregation, and common subplan elimination.
2. **`yaap::PhysicalOperator`** (`planner_hook` -> `PhysicalPlanner::CreatePlan`): Persisted inside `OptimizerPlanBundle`. Nodes retain `yaap::Expression` AST pointers and symbolic `ColumnBinding(table_index, column_index)` references without `DataChunk` `chunk_slot` assignments, `TupleDataLayout` byte offsets, compiled `ExprProgram` bytecode, or pipeline boundaries.
3. **Leader's 1st `pipeline::PhysicalOperator` C++ tree** (`ExecutorStart` -> `BuildPipelineFromOptimizerPlan`): Rebuilt from scratch on every query execution. During this walk, `yaap_opt_translator` re-opens catalog relations (`ScopedRelation::Open`, `get_attname`), recomputes `ColumnSchema` and `TupleDataLayout`, recompiles every `ExprProgram` from AST, performs dozens of small `dsa_allocate0` calls (6 separate allocations per `ExprProgram` alone), and eagerly allocates mutable per-run `SharedPayload` and `TupleDataCollection` structures inside `state->runtime_dsa`.
4. **DSA `PipelineDescriptor[]` + `OpDescriptor[]`** (`ExecutorRun` -> `MetaPipeline::Build` + `LeaderSerializePipelines`): Slices the first C++ tree into `Pipeline`s and copies operator metadata into DSA POD descriptors (performing additional `dsa_allocate0` calls in `EmitFilter`, `EmitProjection`, and `EmitHashAgg`).
5. **Leader's 2nd `pipeline::PhysicalOperator` C++ tree + Worker trees** (`pipeline_leader.cpp` & `pipeline_worker_main.cpp` -> `WorkerReconstructPipelines`): When `leader_participates` is active (default), the leader does not execute its 1st C++ tree; instead, both the leader and every background worker deserialize `OpDescriptor[]` back into process-local `pipeline::PhysicalOperator` trees so operator instances bind to DSA `OpDescriptor` runtime stats and shared-payload slots.

Additionally, `WITH RECURSIVE` (`yaap_recursive_executor.cpp` -> `LowerAndRunBranchEpoch`) re-runs AST lowering and `ExprProgram` compilation on the recursive branch during **every fixpoint iteration**.

---

## 2. Guiding Principle & Target Architecture

### Core Principle: One Persistent Physical Plan, Not One Physical IR

Reducing **persisted** plan representations does not mean collapsing distinct compilation phases into a single monolithic pass. Physical planning and physical lowering solve fundamentally different problems:

| Dimension | Physical Planning (`PhysicalPlanner`) | Physical Lowering & Pipeline Compilation |
|---|---|---|
| **Primary Responsibility** | Algorithm & access-path selection | Execution organization & memory layout |
| **Join Decisions** | Join algorithm & build/probe side selection | Hash table / radix tuple layout & key slots |
| **Aggregate Decisions** | `HashAggregate` vs `PerfectHashAggregate` | State payload offsets & accumulator bindings |
| **Expressions** | Type resolution & function binding | Register bank allocation & `ExprProgram` bytecode |
| **Dataflow** | Physical properties (ordering, partitioning) | Pipeline templates, stages & Event DAG templates |
| **Cost Model** | Uses cardinality & cost estimation | Deterministic lowering over chosen algorithms |

Accordingly, `pg_yaap` separates **transient compile-time IRs** from **the single persistent physical plan** and **per-execution runtime state**:

```text
[Compile Once: planner_hook]
  LogicalOperator (relational algebra IR, transient)
    -> PhysicalOperator (lightweight physical planning IR, transient — destroyed after compile)
    -> Physical Lowering & Pipeline Compilation
    -> CompiledPhysicalPlan (ONLY persistent physical plan stored in OptimizerPlanBundle)
         - OpSpec[] / OpStageSpec[]
         - FlatExprProgramDesc[] (with LOAD_RUNTIME_PARAM)
         - PipelineTemplate[] & EventDAGTemplate[]
         - SharedChannelSpec[] & StrategyChoicePoint[]

[Every Execution: Bind -> Activate -> Attach -> Execute]
  1. RuntimeBinding:
       Populate RuntimeParamTable ($1..$N, snapshot SQLValueFunction);
       resolve StrategyChoicePoint[] & dynamic partition bitmaps.
  2. SharedStateInitialization:
       Publish immutable plan image (direct bundle read for 1-process; 1x aligned memcpy to DSA for parallel);
       allocate StageExecSlot[num_stages] & SharedChannelState[num_channels] for active pipelines.
  3. WorkerAttachment:
       Symmetric AttachOperatorKernels() in Leader and Background Workers.
  4. Execution:
       Lazy operator-driven expression evaluation & Event DAG scheduling.
```

PostgreSQL parallel workers are spawned by `postmaster` with independent address spaces (ASLR) and private `MemoryContext` heaps, so C++ objects with vtables cannot be shared directly. Keeping `CompiledPhysicalPlan` as a flat, relocatable, read-only byte image while instantiating lightweight process-local execution kernels in both leader and workers matches PostgreSQL's multi-process execution model cleanly.

---

## 3. Orthogonal Identity & Runtime State Model

A single physical operator frequently spans multiple execution stages across different pipelines (for example, Radix Hash Join spans partition, recursive repartition, build, probe, and spill stages; `HashAggregate` spans sink, combine, finalize, and output scan stages). Conflating operator identity, stage execution, and cross-stage shared state under a single `operator_id` entangles runtime telemetry, scheduling, and memory reclamation.

The runtime data model therefore distinguishes **three orthogonal identifiers**:

| Identifier | Scope & Responsibility | Compile-Time Spec | Per-Execution DSA State |
|---|---|---|---|
| **`OperatorId`** | Identifies the logical/physical operator (`HashJoin #3`, `HashAggregate #5`) for `EXPLAIN (ANALYZE)` attribution, plan lineage, and operator-level configuration. | `OpSpec` | Aggregated attribution view over owned stages |
| **`StageId`** | Identifies a concrete execution stage mounted inside a specific `PipelineTemplate` (e.g., `HJ_BUILD` stage vs `HJ_PROBE` stage). Owns task scheduling, stage status, and stage-granular metrics. | `OpStageSpec` | `StageExecSlot[stage_id]` (`StageRuntimeStats`, stage control flags) |
| **`SharedChannelId`** | Identifies cross-stage shared data and synchronization state (e.g., join hash table / radix directory, aggregate hash directory, runtime Bloom/MinMax filter, materialize/CTE spool). | `SharedChannelSpec` (`producer_stage_id`, `last_consumer_stage_id`, memory budget tag) | `SharedChannelState[channel_id]` (`dsa_pointer payload_dp`, lifecycle state) |

### Benefits of the 3-ID Separation

1. **Eliminates `DescriptorAliases` Without Overloading `OperatorId`**:
   Build and Probe stages carry distinct `StageId`s (each recording accurate per-stage rows, timing, and task counts) while referencing the same `SharedChannelId` (`join_table_channel_id` and `runtime_filter_channel_id`) declared in their `OpStageSpec`.
2. **Deterministic Early Resource Reclamation**:
   Because every `SharedChannelSpec` records its `producer_stage_id` and `last_consumer_stage_id`, the scheduler releases shared hash tables, intermediate spools, and `YaapBufferSharedState` memory reservations immediately when the last consumer stage finishes, rather than holding memory until `ExecutorEnd` or relying on ad-hoc per-operator callbacks.

---

## 4. Static Compile-Time Templates vs. Dynamic Runtime Activation

`CompiledPhysicalPlan` must not require the runtime execution topology or parallelism parameters to be 100% frozen at `planner_hook` time. In particular, parameterized `LIMIT $1` (`TopN` vs full `Order`, or `LIMIT 0` short-circuiting), runtime worker availability, and adaptive Radix Hash Join execution depend on runtime inputs.

### Compile-Time vs. Runtime Responsibility Boundary

| Compile Time (`CompiledPhysicalPlan`) | Runtime (`Bind` / `Activate` / `Execute`) |
|---|---|
| `OpSpec` & `OpStageSpec` configurations | Chosen execution strategy at `StrategyChoicePoint` |
| `ColumnSchema` & `TupleDataLayout` byte offsets | Active leaf partition bitmap & `AccessShareLock` acquisition |
| `ExprProgram` register bytecode | Bound `RuntimeParamTable` values (`$1..$N`, `SQLValueFunction`) |
| `PipelineTemplate[]` & `StrategyChoicePoint[]` | `PipelineActivation` (active pipeline mask & chosen variant) |
| `EventDAGTemplate` dependency edges | Concrete `EventInstance` counts & zero-task fast-forwards |
| `SharedChannelSpec` protocols | Allocated `SharedChannelState` payloads in DSA |
| Parallel safety & placement constraints (`LEADER_ONLY`, max threads hint) | Actual launched worker count, Radix partition fanout, spill decisions & task counts |

### Rules for Strategy Choice Points & Adaptive Execution

1. **Kernel-Only Substitution vs. Subgraph Variant Selection**:
   - Replacing an execution kernel inside `AttachOperatorKernels()` is permitted **only** when the stage topology, pipeline breaker boundaries, and `SharedChannelState` protocol are identical.
   - When candidate strategies require different state layouts or finalize/drain protocols (such as `TopN` heap sink vs `PhysicalOrder` external sorter + `PhysicalLimit` under `ORDER BY ... LIMIT $1`), `CompiledPhysicalPlan` encodes an explicit `StrategyChoicePoint` with bounded pre-compiled stage/channel specs (or a unified Order/TopN sink channel protocol). The concrete variant is selected during **`RuntimeBinding` (`PipelineActivation`)** *before* `SharedChannelState` allocation and `AttachOperatorKernels()` run.
2. **Runtime Parallelism & Radix Adaptivity Stay Unfrozen**:
   - Radix Hash Join partition fanout, recursive repartitioning depth, spill file creation (`SharedFileSet`), and `GetCombineTaskPlan()` / `GetFinalizeTaskPlan()` / `NextPostStreamSubStage()` task counts remain computed dynamically at execution time from `YaapBufferSharedState` memory budgets and actual worker counts.

---

## 5. Relocatable Plan Image (`RelSlice<T>`) & `CompiledPlanArena` Constraints

All immutable plan structures live inside a single contiguous byte buffer (`CompiledPlanArena`) addressed exclusively via 32-bit relative byte offsets (`RelSlice<T>`).

### Scope & Hard Mechanical Invariants

`CompiledPlanArena` is strictly an **in-memory, same-binary, same-host IPC and `CachedPlan` image**. It is **not** a cross-version or cross-architecture on-disk file format (avoiding unnecessary endianness, schema-evolution, or backward-compatibility machinery), but it enforces strict memory-safety invariants:

1. **64-Byte Base Alignment & Strict Per-Object Alignment**:
   - Standard `std::vector<uint8_t>` only guarantees `alignof(std::max_align_t)` (16 bytes), which is insufficient for 64-byte cacheline-aligned descriptors or 16/32/64-byte SIMD/wide-int constants.
   - `CompiledPlanArena` owns a 64-byte aligned buffer (`AlignedByteBuffer`, allocated with 64-byte alignment), and parallel execution copies the frozen image into a 64-byte aligned DSA region.
   - `ArenaBuilder::AllocateSlice<T>(count)` aligns every sub-allocation to `std::max<size_t>(alignof(T), 8)` and asserts `alignof(T) <= 64`. `RelSlice<T>::Resolve()` validates base alignment in debug builds.
2. **Compile-Time Relocatability Gate (`static_assert`)**:
   - `RelSlice<T>` enforces at compile time:
     ```cpp
     static_assert(std::is_trivially_copyable_v<T>, "RelSlice<T> requires trivially copyable T");
     static_assert(std::is_trivially_destructible_v<T>, "RelSlice<T> requires trivially destructible T");
     static_assert(std::is_standard_layout_v<T>, "RelSlice<T> requires standard-layout T");
     static_assert(!std::is_polymorphic_v<T>, "RelSlice<T> forbids virtual functions");
     ```
   - Raw pointers, `std::string`, `std::vector`, `dsa_pointer`, `pg_atomic_*`, and polymorphic classes are forbidden inside Arena-resident structs.
3. **Checked 32-Bit Offset & Allocation Arithmetic**:
   - Every slice allocation checks `uint64_t(count) * sizeof(T)` and `aligned_offset + byte_size <= kMaxCompiledPlanBytes` (`<= UINT32_MAX`) without unsigned wraparound, throwing a clean compilation error/fallback if exceeded.
4. **Zero Mutable Fields & Freeze-Before-Publish Discipline**:
   - `OpSpec` and `OpStageSpec` contain **zero** execution-mutable members.
   - `CompiledPlanArenaBuilder::Freeze()` seals the buffer into an immutable `FrozenCompiledPlan` (`const` view only). Once frozen—and especially once exposed to `OptimizerPlanBundle` or copied to DSA for workers—no mutation, append, or reallocation is possible.

### Core Arena Data Structures

```cpp
template <typename T>
struct RelSlice {
    static_assert(std::is_trivially_copyable_v<T>, "RelSlice<T> requires trivially copyable T");
    static_assert(std::is_trivially_destructible_v<T>, "RelSlice<T> requires trivially destructible T");
    static_assert(std::is_standard_layout_v<T>, "RelSlice<T> requires standard-layout T");
    static_assert(!std::is_polymorphic_v<T>, "RelSlice<T> forbids polymorphic T");
    static_assert(alignof(T) <= 64, "RelSlice<T> alignment exceeds 64B arena base alignment");

    uint32_t byte_offset = 0;  // Offset from CompiledPlanHeader base (0 = empty)
    uint32_t count = 0;

    constexpr bool empty() const noexcept { return count == 0 || byte_offset == 0; }

    const T *Resolve(const void *image_base) const noexcept {
        if (empty())
            return nullptr;
        const auto *ptr = static_cast<const uint8_t *>(image_base) + byte_offset;
        Assert(reinterpret_cast<uintptr_t>(ptr) % alignof(T) == 0);
        return reinterpret_cast<const T *>(ptr);
    }
};

struct FlatExprProgramDesc {
    RelSlice<yaap::core::BoundExprDesc>             exprs;
    RelSlice<yaap::core::SerializedExprStep>        steps;
    RelSlice<yaap::core::StepOperand>               extra_args;
    RelSlice<char>                                  const_bytes;
    RelSlice<yaap::core::SerializedFunctionBinding> func_bindings;
    RelSlice<uint8_t>                               host_func_blob;
};

enum class RuntimeParamSourceKind : uint8_t {
    PARAM_EXTERN   = 0,  // PostgreSQL $1 .. $N (ParamListInfo)
    SQL_VALUE_FUNC = 1,  // CURRENT_TIMESTAMP, CURRENT_DATE, CURRENT_USER, etc.
};

struct RuntimeParamSpec {
    RuntimeParamSourceKind  kind = RuntimeParamSourceKind::PARAM_EXTERN;
    uint8_t                 _pad0 = 0;
    uint16_t                slot_idx = 0;
    uint32_t                param_id_or_op = 0;  // 1-based paramid or SQLValueFunctionOp
    uint32_t                pg_type_tag = 0;
    int32_t                 typmod = -1;
    uint32_t                collation_tag = 0;
    yaap::core::LogicalType target_type{};
};

struct CompiledPlanHeader {
    uint32_t magic;               // 'YAAP' (0x50414159)
    uint32_t binary_abi_tag;      // Compile-time sizeof/layout sanity tag for same-binary assertion
    uint32_t total_bytes;         // Total 64B-padded byte size of the frozen arena
    uint32_t max_alignment;       // Always 64
    uint32_t num_operators;       // Dense OperatorId count [0 .. num_operators)
    uint32_t num_stages;          // Dense StageId count [0 .. num_stages)
    uint32_t num_shared_channels; // Dense SharedChannelId count [0 .. num_shared_channels)
    uint32_t num_runtime_params;  // Dense param slot count [0 .. num_runtime_params)
    uint32_t main_epoch_idx;
    RelSlice<RuntimeParamSpec>    param_specs;
    RelSlice<OpSpec>              operators;
    RelSlice<OpStageSpec>         stages;
    RelSlice<SharedChannelSpec>   channels;
    RelSlice<StrategyChoicePoint> choice_points;
    RelSlice<CompiledEpochSpec>   epochs;
};
```

---

## 6. Parameter Binding vs. Lazy SQL Expression Evaluation

**Parameter binding and expression evaluation are strictly separate stages.** Moving lowering to compile time must never turn lazy SQL expressions or operator-scoped validations into unconditional `ExecutorStart` eager evaluation, which would violate PostgreSQL semantics.

### Runtime Parameter Binding (`RuntimeParamTable`)

1. **`StepKind::LOAD_RUNTIME_PARAM`**:
   - Added to `yaap::core::StepKind` (`imm_u64 = param_slot_idx`).
   - Inside `ExprExecutor::ExecuteRange`, `LOAD_RUNTIME_PARAM` reads `EvalCtx::runtime_params[slot_idx]` and obeys the exact `can_emit_const_slot` mask-frame contract used by `CONST_*` steps (falling back to masked `FillConstantScalarRows` inside short-circuit `CASE`/`COALESCE`/`AND`/`OR` frames and propagating `decimal_special::Note()`).
   - For `BPCHAR` runtime parameters, `ExprCompiler` clears `kFlagBpcharSingleByte` and normalizes the parameter slot to the `STRING` bank so multi-byte UTF-8 inputs (e.g. `'中'`) promote single-byte `BPCHAR(1)` column operands cleanly via `kChar1ByteToStr`.
2. **What `RuntimeBinding` Does (and Does Not Do)**:
   - `RuntimeBinding` only marshals already-typed `ParamExternData` (`$1..$N`) from `ParamListInfo` (invoking `prmfetch` hook if lazy) and transaction/statement-snapshot `SQLValueFunction` values into `RuntimeParamTable`.
   - Any explicit SQL cast (`$1::int2`), arithmetic (`$1 + 1`), function call, or domain/range check over `$1` remains inside compiled `ExprProgram` bytecode and executes **only when its owning operator stage actually processes rows**.

### PostgreSQL Semantic Preservation Matrix

| SQL Construct / Edge Case | Hazard of Eager `ExecutorStart` Evaluation | Required PostgreSQL-Compliant Lazy Semantics |
|---|---|---|
| **1. `PERCENTILE_CONT($1)` / `PERCENTILE_DISC($1)`** | Validating `$1 in [0, 1]` unconditionally in `ExecutorStart` breaks `SELECT k, percentile_cont($1) WITHIN GROUP (ORDER BY v) FROM empty_t GROUP BY k` when 0 groups exist (and breaks `LIMIT 0` above an aggregate). | Validate `$1` lazily inside aggregate group output/initialization (`GatherAggListState` when `n_rows > 0`): ungrouped agg on an empty table synthesizes 1 group and validates `$1` (matching PG `ordered_set_startup`), whereas `GROUP BY k` with 0 groups or an unpulled `LIMIT 0` child produces 0 groups and **never** raises a spurious error. |
| **2. `LIMIT $1` / `OFFSET $1` & `LIMIT 0`** | Evaluating child expressions or downstream casts when `LIMIT 0` is active raises false division-by-zero / overflow errors. | Validate negative `LIMIT`/`OFFSET` (`ERRCODE_INVALID_ROW_COUNT_IN_LIMIT_CLAUSE` / `OFFSET`) when the `Limit`/`TopN` stage activates (matching PG `ExecLimit` `recompute_limits`). When resolved `LIMIT == 0`, deactivate upstream producer pipelines so child expressions never execute. |
| **3. `CASE WHEN` / `COALESCE` / `AND` / `OR`** | Eagerly evaluating `$1::int2` or `1 / $1` outside taken branches breaks short-circuiting. | Keep all casts and operations on `$1` as `ExprProgram` steps behind `LOAD_RUNTIME_PARAM`, guarded by `ExprExecutor` `MaskFrame` selection vectors. |
| **4. `VALUES ($1, 1 / 0, ...)`** | Evaluating `VALUES` in `planner_hook` breaks `EXPLAIN SELECT * FROM (VALUES (1/0))`; evaluating all `VALUES` rows in `ExecutorStart` breaks `SELECT * FROM (VALUES (1/0)) LIMIT 0` and early-stopping `LIMIT 1`. | Compile `VALUES` row/batch `ExprProgram`s into `CompiledPlanArena` without executing them at plan time or `ExecutorStart`; evaluate rows lazily chunk-by-chunk inside `ValuesScan::GetData`. |
| **5. Dynamic Partition Pruning (`WHERE dt = $1`)** | Must preserve static `parts=K` in `EXPLAIN` while pruning and locking surviving leaves before `EnterParallelMode()` at execution. | Perform static constant-only pruning in `planner_hook`. For parameterized scan filters, compute `active_partition_bitmap` during `RuntimeBinding` (only if the scan pipeline is active!) and acquire `LockRelationOid(leaf_oid, AccessShareLock)` on active leaves before `EnterParallelMode()`. |
| **6. Cursors & `ExecutorReScan`** | Stale bound parameters or mutated stage state across rescans / nested executions. | Re-run `RuntimeBinding` (`RuntimeParamTable` + `PipelineActivation`) and reset `StageExecSlot[]` / `SharedChannelState[]` on `ExecutorReScan` while keeping `CompiledPhysicalPlan` untouched. |
| **7. `QueryDesc` Remnants (`sourceText`, `plan_rows`)** | `ParseOrderDirections(queryDesc->sourceText)` re-parses SQL text; `plan_rows` is hardcoded `1.0`. | Require complete `ascending` / `nulls_first` vectors from `QueryBinder` / `PhysicalPlanner`, delete `ParseOrderDirections`, and derive initial capacities from `estimated_cardinality`. |

---

## 7. `CachedPlan` Invalidation, Fallback Contract & Layer Boundaries

### `CachedPlan` Lifetime vs. Cache Invalidation Audit

`YaapPlanTag` reference counting (`MemoryContextRegisterResetCallback` in `optimizer_registry.cpp`) solves **when `OptimizerPlanBundle` memory is freed**, not **when a cached `CompiledPhysicalPlan` becomes stale**. Because `CompiledPhysicalPlan` pre-compiles relation schemas, `TupleDataLayout`s, function bindings, type codecs, collations, and candidate partition lists, `pg_yaap_populate_plannedstmt_deps` must register complete invalidation dependencies on `PlannedStmt` so PostgreSQL's `plancache.c` invalidates the `CachedPlan` whenever underlying catalog objects change:

1. **Relation & Partition Hierarchy Invalidation (`PlannedStmt->relationOids`)**:
   - Register every referenced base table, view, partitioned root, **every traversed intermediate sub-partitioned parent**, and every statically surviving leaf partition in `PlannedStmt->relationOids`.
   - Guarantees plan invalidation via relcache sinval on `ALTER TABLE` (ADD/DROP/ALTER COLUMN, type/typmod change), `ALTER TABLE ... ATTACH/DETACH PARTITION` (at root or intermediate sub-partition levels), and table drops/rewrites.
2. **Function & Operator Invalidation (`PlanInvalItem` -> `PROCOID`)**:
   - Audit and extend dependency collection across **all** lowered operators and synthesized expressions (including implicit `BOUND_CAST`s, `ScalarArrayOpExpr` helpers, hash/equality functions, `CrossProduct`, `Union`, `DelimJoin`, and `RecursiveCTE` alignment casts) so every non-pinned `func_oid >= FirstUnpinnedObjectId` emits a `PROCOID` `PlanInvalItem` (handles `CREATE OR REPLACE FUNCTION` / `ALTER FUNCTION`).
3. **Type, Domain & Collation Invalidation (`PlanInvalItem` -> `TYPEOID`, `COLLOID`)**:
   - Register every non-pinned `type_oid >= FirstUnpinnedObjectId` (domains, enums, composite types, custom base types) as `TYPEOID` and every non-pinned `collation_oid >= FirstUnpinnedObjectId` as `COLLOID` in `PlannedStmt->invalItems`.
4. **`search_path`, Role & Transactional DDL Rollback**:
   - PostgreSQL's `CachedPlanSource` tracks `search_path` and `PlannedStmt->dependsOnRole` (`extract_query_dependencies`); when `search_path` changes or transactional DDL (`BEGIN; ALTER TABLE ...; EXECUTE ...; ROLLBACK;`) fires sinval messages on commit or rollback, `RevalidateCachedQuery` discards the old `CachedPlan` (triggering `OnPlanTagMemoryContextReset` to release the old `OptimizerPlanBundle`) and invokes `planner_hook` to build a fresh `CompiledPhysicalPlan`.
   - Dedicated regression tests must cover `ALTER TABLE`, `ATTACH/DETACH PARTITION`, `CREATE OR REPLACE FUNCTION`, `SET search_path`, and DDL inside `SAVEPOINT` / `ROLLBACK`.

### Refined Fallback & Error Contract

- **Compile-Time Pre-Registration Fallback**: All static plan-shape, schema, operator capability, and parameter-typmod checks (including rejecting unconstrained generic-plan `NUMERIC` parameters where `boundParams == nullptr && typmod < VARHDRSZ`, so custom plans run on YAAP while generic plans fall back cleanly) execute inside `TryBuildOptimizerPlanCpp` **before** `OptimizerPlanBundle` registration. Any unsupported static shape returns `BuildPlanOutcome::UNSUPPORTED` and falls back to PostgreSQL without error.
- **Runtime Parameter-Value Errors**: Once a `CompiledPhysicalPlan` is registered, there is no silent mid-execution fallback to PostgreSQL (`AGENTS.md` Core Invariant #2). Runtime failures caused by concrete parameter values (e.g. `EXECUTE p(-1)` for `LIMIT $1`, division by zero, cast overflow, out-of-range percentile fraction) raise the exact PostgreSQL SQLSTATE error via `ereport(ERROR)`.

### 4-Layer Library & Exception Firewall Compliance

- **`src/core/` (`libyaap_core.a`) & `src/optimizer/` (`libyaap_optimizer.a`)**: Remain 100% free of PostgreSQL headers, `Oid`, `Datum`, and `*OID` constants (`scripts/check_layer_deps.sh`).
- **PG / C++ Exception Firewall**: All catalog accesses during compile-time lowering use `InvokePgKernelCall` + RAII guards (`ScopedRelation`, `ScopedPallocPtr`) inside `TryBuildOptimizerPlanCpp`, guaranteeing zero `siglongjmp` leaks across C++ frames.

---

## 8. Expected Performance Profile & Phase-Granular Telemetry

### Expected Impact by Workload Class

| Workload Scenario | Expected Gain | Primary Mechanism |
|---|---|---|
| High-QPS short analytical queries | **High** | Eliminates duplicate leader C++ tree construction, small DSA allocations, and descriptor serialization/deserialization |
| `PREPARE` + `EXECUTE` (Generic Plan) | **High** | Amortizes catalog lookup, `TupleDataLayout`, `ExprProgram` compilation, and pipeline slicing across executions |
| Complex expression-heavy queries | **High** | Compiles & runs CSE on `ExprProgram` once instead of per execution |
| High-DOP parallel queries (many workers) | **Moderate–High** | Single contiguous 64B-aligned image copy + symmetric `AttachOperatorKernels()` reduces worker startup latency |
| `WITH RECURSIVE` (many fixpoint iterations) | **Very High** | Eliminates per-iteration AST re-lowering and alignment Cast `ExprProgram` recompilation |
| Long-running OLAP (e.g. TPC-H SF100) | **Modest** | Runtime is dominated by Hash Join / Aggregate core compute and memory bandwidth, which are unchanged |
| Cold-cache I/O bound scans | **Minimal** | Bottlenecked on storage / buffer manager `ReadStream` I/O |

Note that for **ad-hoc (non-prepared) queries**, compile-time lowering shifts expression compilation and layout computation from `ExecutorStart` into `planner_hook`. Net wall-clock latency still improves by eliminating intermediate object construction, duplicate leader trees, and per-field DSA serialization, while `Planning Time` in `EXPLAIN` will reflect the moved compilation work.

### Mandatory 7-Stage Timing Telemetry

To prevent misattributing shifts between planning and execution time, `pg_yaap` will record seven distinct phase timers (exposed via execution trace / `EXPLAIN (ANALYZE)` summary):

1. `LogicalOptimization`
2. `PhysicalPlanning`
3. `PhysicalCompilation`
4. `RuntimeBinding`
5. `SharedStateInitialization`
6. `WorkerAttachment`
7. `Execution`

---

## 9. Five-Phase Incremental Rollout Plan

To isolate **data-structure refactoring** from **SQL semantic hazards** and **planner/cache lifecycle changes**, implementation proceeds in five independently testable phases:

### Phase 1 — Reorganize Runtime Data Model (Executor-Internal, Low Semantic Risk)
- Introduce orthogonal `OperatorId`, `StageId`, and `SharedChannelId` across `src/executor/runtime/`.
- Split mutable runtime state (`StageExecSlot[stage_id]` and `SharedChannelState[channel_id]`) cleanly away from immutable `OpStageSpec` metadata, and delete `DescriptorAliases`.
- Keep the existing `planner_hook` / `ExecutorStart` boundary completely unchanged.

### Phase 2 — Unified Relocatable Plan Image (`RelSlice<T>` & Aligned `CompiledPlanArena`)
- Implement 64B-aligned `CompiledPlanArena`, `RelSlice<T>` static type gates, checked 32-bit offset arithmetic, and `FrozenCompiledPlan`.
- Build `CompiledPhysicalPlan` inside `ExecutorStart` (still using runtime values initially) and unify Leader and Background Worker mounting around a single symmetric `AttachOperatorKernels()` path.
- Eliminate the leader's unused 1st `pipeline::PhysicalOperator` tree, `LeaderSerializePipelines` (`Emit*`), and `FreeSerializedPipelines`.

### Phase 3 — Decouple Runtime Parameters & Verify Lazy SQL Semantics (Highest Semantic Risk)
- Add `StepKind::LOAD_RUNTIME_PARAM` and `RuntimeParamTable` binding (`$1..$N`, `SQLValueFunction`, `BPCHAR` `STRING`-bank normalization).
- Migrate `LIMIT`/`OFFSET` (`StrategyChoicePoint` + `LIMIT 0` pipeline deactivation), lazy chunked `VALUES` evaluation, group-scoped `PERCENTILE_CONT`/`DISC` validation, dynamic partition pruning bitmaps, cursor/`ExecutorReScan` rebinding, and `ParseOrderDirections` removal one feature at a time.
- Run exhaustive differential testing across Custom Plan, Generic Plan, multi-worker parallel runs, and vanilla PostgreSQL baseline—still inside Executor before moving across the `planner_hook` boundary.

### Phase 4 — Move Physical Compilation to `planner_hook` & Harden `CachedPlan` Invalidation
- Run `LogicalOperator -> transient yaap::PhysicalOperator -> CompiledPhysicalPlan` inside `TryBuildOptimizerPlanCpp` (`planner_hook`), destroy the transient `yaap::PhysicalOperator` immediately after compilation, and persist only `CompiledPhysicalPlan` on `OptimizerPlanBundle`.
- Complete the `PlannedStmt` invalidation audit (`relationOids` for full partition trees, `PROCOID`, `TYPEOID`, `COLLOID`, `search_path`, and transactional DDL `ROLLBACK` / `SAVEPOINT` tests).
- Wire up the 7-stage timing telemetry across planner and executor hooks.

### Phase 5 — Multi-Epoch `WITH RECURSIVE` Compilation & Legacy Cleanup
- Pre-compile `WITH RECURSIVE` anchor, recursive step (including schema-alignment Cast `ExprProgram`), and outer consumer into multi-epoch `CompiledEpochSpec[]` inside `CompiledPhysicalPlan`.
- Remove obsolete legacy translator/serializer code paths and slim down the transient `yaap::PhysicalOperator` IR strictly to physical planning concerns.

**Per-Phase Quality Gate**: Every phase must independently pass `meson test` (`yaap_core_unit`, `yaap_optimizer_unit`, `pg_yaap_layer_deps`), PostgreSQL regression / feature suites (`support_more_features.py`, `decimal_special_values.py`, `phase0_correctness.py`), TPC-H, TPC-DS, and Custom vs. Generic vs. multi-process differential verification.

---

## 10. Non-Goals & Follow-Up Track: `pipeline::ExecOperator` Kernel Decomposition

This refactoring resolved plan representation multiplicity, repeated lowering, DSA serialization overhead, shared-state ownership, and `CachedPlan` reuse, **without** simultaneously rewriting the internal C++ virtual interface of `pipeline::ExecOperator` (`src/executor/runtime/exec_operator.hpp`, formerly `pipeline::PhysicalOperator`).

Currently, `pipeline::ExecOperator` fuses ~30 virtual methods covering `Source` (`GetData`), streaming `Operator` (`Execute`, `ExecuteInPlace`, `FinalExecute`), `Sink` (`SinkChunk`, `FinishLocalSink`, `Combine`, `Finalize`, `FinalizePartition`), substage scheduling (`NextPreStreamSubStage`, `NextPostStreamSubStage`, `ExecutePrepareTask`), and post-stream draining (`DrainOutput`) onto a single fat base class.

Now that compile-time lowering is in place and every `OpStageSpec` maps cleanly 1-to-1 to a single stage role, decomposing `pipeline::ExecOperator` into narrow, role-specific execution kernel interfaces (`SourceKernel`, `TransformKernel`, `SinkKernel`, and `StageController`) remains a dedicated follow-up refactoring track to reduce the complexity of authoring new operators.
