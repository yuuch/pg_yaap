# pg_yaap DuckDB-Style Pipeline Runtime 架构文档（PostgreSQL 多进程适配版）

## 1. 背景与设计目标

`pg_yaap` 是运行在原生 PostgreSQL 18 多进程架构上的向量化 OLAP 引擎，主执行链路为：

```text
PostgreSQL Query
  -> Logical Operator Tree -> Logical Optimization -> Physical Operator Tree
  -> PipelineCompiler -> FrozenCompiledPlan -> DSM / DSA
  -> Worker AttachOperatorKernels -> Pipeline Runtime
```

重构前的 Pipeline Runtime 采用硬编码三阶段映射（`kEventsPerPipeline = 3`，`pipeline_id = event_id / 3`，`task_kind = event_id % 3 + 1`）。随着 Hybrid Hash Join 与外部溢写（External Spill / Recursive Repartitioning）引入，旧运行时在通用 `TaskScheduler` 内叠加了 `RUN` 子阶段调度（`NextPreStreamSubStage`、`NextPostStreamSubStage`、`AdvanceRunStage`、`ExecutePrepareTask`、`DrainOutput`、`DrainOperatorSuffix`），导致 Event DAG、通用调度器与算子内部状态机职责重叠，且重度分区准备/溢写逻辑侵入调度临界区。

本次重构以 DuckDB（参考源码提交 `6d899570410ff19f7630f2aca1bbefae7e8e49a2`，对应 `src/parallel/{meta_pipeline,pipeline,pipeline_executor,event,pipeline_event,pipeline_finish_event,pipeline_complete_event}.cpp` 与 `src/execution/operator/join/{physical_join,physical_hash_join}.cpp`）为蓝本，结合 `pg_yaap` 跨进程无共享虚拟地址空间（DSM/DSA + `FrozenCompiledPlan`）的工程约束，落地 **DuckDB-style Pipeline Runtime for PostgreSQL Multi-process Execution**。

核心职责边界：
- **Pipeline**：仅描述单条流式数据通路（`Source -> MidOps[] -> Sink`）。
- **MetaPipeline**：描述共享同一个逻辑 Sink 的一组生产者 Pipeline 的完整汇聚生命周期（局部槽位租约、多生产者完成屏障、提前饱和传播、单次 `SINK_COMBINE -> SINK_FINALIZE`）。
- **Event**：描述显式编译出的执行依赖节点与通用动作（`PIPELINE_RUN`、`OPERATOR_WORK`、`SINK_COMBINE`、`SINK_FINALIZE`、`BARRIER`），彻底解除与 Pipeline 数量的固定比例绑定。
- **Task**：描述放入全局 `DsmTaskQueue` 的 24 字节纯 POD 可执行工作单元（`TaskDescriptor`），由任意空闲 Worker 进程认领执行。
- **Operator**：独占维护自身算法状态机（如 Hybrid Hash Join 批次选择、递归重分区、段固定与哈希表构建），重计算与 I/O 全部在 Worker Task 内执行，`TaskScheduler` 仅做 O(1) 元数据状态推进与任务入队。

非目标约束：不引入 Velox `Driver`、`Future`、`JoinBridge`、`OperatorCoordinator`、跨进程协程或第二套任务队列。

## 2. 编译期显式表示（`FrozenCompiledPlan`）

`PipelineGraphBuilder`（`src/executor/compiler/pipeline_graph_builder.hpp`）将物理算子树一次性编译为 64 字节对齐、纯相对偏移（`RelOffset` / `RelSlice`）的 `FrozenCompiledPlan`，头部 `CompiledPlanHeader` 包含：

1. `PipelineSpec[]`：记录每条 Pipeline 的 `stage_offset`、`stage_count`、所属 `meta_pipeline_id` 与上游依赖切片。
2. `MetaPipelineSpec[]`：记录共享同一 Sink（相同 `SharedChannelId` 或 `OperatorId`）的全部成员 `pipelines`、`sink_pipeline_id`、`sink_channel_id`、`sink_operator_id` 及代表该 `MetaPipeline` 彻底就绪的 `completion_event_id`。
3. `EventSpec[]`：显式事件图节点数组。每个 `EventSpec` 携带 `event_id`、`action`（`EventAction`）、`pipeline_id`、`meta_pipeline_id`、`target_stage_id`、`operator_id`、`stage_role`、`initial_deps` 与 `successors` 切片，编译期通过 Kahn 拓扑校验拒绝任何环路。
4. `SharedChannelSpec[]`：统计精确的消费者引用计数 `consumer_count`（覆盖 `MATERIALIZE` 源、多分支非 Hybrid `HASH_JOIN` / `CROSS_PRODUCT` 探测算子及 `HASH_JOIN_SOURCE` 子源），由 `PublishPlanImage` 初始化到 `SharedChannelState::remaining_consumers`。

`EXPLAIN`（`FormatCompiledPipelineSummary`）直接输出每条 Pipeline 的 `[Meta M]` 归属、`MetaPipelines (...)` 成员列表与 `Compiled Event Graph (...)` 显式拓扑。

## 3. MetaPipeline 与多生产者共享 Sink 协议

两类核心多生产者场景统一收敛到 `MetaPipeline`：
- **Hybrid Hash Join 额外子源流水线**：主探测流水线与 `CreateChildSourcePipeline` 生成的子源流水线同属一个 `MetaPipeline`，共享下游中间算子链与末端 Sink。
- **`UNION ALL` 多分支汇聚**：`MergeMetaPipelinesIntoFirst` 将各分支 `MetaPipeline` 合并，直接共享下游 `MATERIALIZE`、`WINDOW`（`fuse_direct_union`）或 `OUTPUT` Sink。

跨进程共享状态 `MetaPipelineShmState`（位于 DSA `control->meta_pipeline_states_root`）保障三项不变量：
1. **稠密独占局部槽位租约（`MetaSlotLeaseGuard`）**：同一 `MetaPipeline` 内的任意生产者任务在执行期间从 `[0, slot_capacity)` 顺序原子租用空闲槽位并绑定到 `ExecCtx::task_index`，维护单调水位 `used_slot_count`。多条生产者 Pipeline 串行或交错写入同一 Sink 时绝不发生局部注册表槽位冲突，且 `SINK_COMBINE` 只需扫描 `[0, used_slot_count)` 稠密区间。
2. **跨生产者提前饱和传播（`sink_saturated`）**：当 `LIMIT` 或 `LeaderOutputSession` 满足早停条件且下游无阻塞早停算子（`BlocksUpstreamEarlySaturation() == false`）时，直接在 `MetaPipelineShmState::sink_saturated` 置位，自动跳过该 `MetaPipeline` 内尚未启动的后续生产者流水线并安全回收上游状态。
3. **单次 Finalize 强校验（`finalized_once`）**：`SINK_COMBINE` 依赖该 `MetaPipeline` 内所有成员 `PIPELINE_RUN` 事件完成；`SINK_FINALIZE` 通过 `pg_atomic_exchange_u32(&meta->finalized_once, 1)` 强制校验每个 Epoch 内至多执行一次。

## 4. Hybrid Hash Join 三角色拆分与零重度调度器原则

参考 DuckDB `PhysicalJoin::BuildJoinPipelines` 与 `HashJoinGlobalSourceState`，Hybrid Hash Join 拆分为三个职责正交的角色，通过 `primary_channel`（`HashJoinSharedPayload`）与 `secondary_channel`（`ProbePayload`）跨进程协作：

1. **角色一：Build Sink + Build Preparation（`OpKind::HASH_JOIN` / `ExecHashJoin`）**
   - 在 Build `MetaPipeline` 中完成 `PIPELINE_RUN -> SINK_COMBINE -> SINK_FINALIZE` 后，编译器显式追加一个 `EventAction::OPERATOR_WORK` 事件作为该 Build `MetaPipeline` 的 `completion_event_id`。
   - `PlanHashJoinBuildPrepWork` 在 `TaskScheduler` 内仅做 O(1) 元数据检查，分波次派发 Worker 任务：`kHjWorkBuildPrepInit`（在 Worker 内分配 `ProbePayload`、按内存预算选择 `initial_mask` 并创建 `initial_batch_dp`）-> `kHjWorkPinInitial`（并行固定段）-> `kHjWorkBuildInitial`（并行构建初始批次哈希表）。全部完成后才解锁下游 Probe `MetaPipeline`。

2. **角色二：纯流式探测中间算子（`OpKind::HASH_JOIN_PROBE` / `ExecHashJoinProbe`）**
   - `IsSource() == false, IsSink() == false, HasFinalExecute() == true`。
   - `Execute` 对命中 `initial_mask` 的行直接探测初始驻留批次并向下游流式产出，对未命中的延迟分区行写入进程本地分段缓冲（受预算门控自动溢写）；`FinalExecute` 将本地分段链原子头插发布到 `ProbePayload::chains[slot * partitions + part]`（天然支持多条上游探测流水线累加同一探测通道）。

3. **角色三：独立子源流水线（`OpKind::HASH_JOIN_SOURCE` / `ExecHashJoinSource`）**
   - `IsSource() == true, IsSink() == false, HasMultiWaveSource() == true`，作为编译器在同一 `MetaPipeline` 内构造的真实子 Pipeline 的 `source` 算子，依赖该 `MetaPipeline` 内所有前置探测 Pipeline 完成。
   - `PlanNextSourceWave` 在 `TaskScheduler` 内仅做 O(1) 阶段元数据切换（若全内存命中且无需扫描未匹配 Build 行，0 任务直接完成并在 `FinishEvent` 中释放批次与 Build 载荷）：
     - 需要输出初始批次未匹配/位图结果（`RIGHT` / `FULL` / `BUILD_SEMI` / `BUILD_ANTI`）时，派发 `PIPELINE_RUN` 流式扫描波次；
     - 存在延迟/溢写分区时，派发单任务 `OPERATOR_WORK`（`kHjWorkPrepareNextBatch`），**在 Worker Task 内**完成上一批次回收、空分区剪枝、段驱逐、递归重分区（`RepartitionAndPushSubItems`）与下一批次分配；随后依次派发 `kHjWorkPinDeferredBatch`（`OPERATOR_WORK`）、`kHjWorkBuildDeferredBatch`（`OPERATOR_WORK`）、延迟分区并行探测（`PIPELINE_RUN`）及未匹配 Build 行并行扫描（`PIPELINE_RUN`），产出的 `DataChunk` 经标准迭代式 `PipelineExecutor`（`PushChunkThroughPipeline` + `in_process_ops` 显式回溯栈）流经下游算子直达共享 Sink。
   - 多个连续 Hybrid Hash Join（如 `A JOIN B JOIN C`）在编译期自然展开为同一 `MetaPipeline` 内的有序流水线链：`P0 (Scan A -> Probe B -> Probe C -> Sink)` -> `P1 (JoinSource B -> Probe C -> Sink)` -> `P2 (JoinSource C -> Sink)`，无需任何递归子阶段黑盒。

## 5. 已清理的旧机制清单

以下旧固定三阶段假设与算子子阶段钩子已从生产代码彻底移除：
- `kEventsPerPipeline = 3` 及所有 `event_id / 3`、`event_id % 3`、`pipeline_id * 3` 映射；
- `TaskKind`、`RunSubKind`、`OperatorSubStagePlan`；
- `TaskScheduler::AdvanceRunStage` 及 `EventShmState` 旧 `run_phase` / `sub_kind` 字段；
- `ExecOperator` 旧虚钩子：`ActivateOperatorRun`、`NextPreStreamSubStage`、`NextPostStreamSubStage`、`ExecutePrepareTask`、`GetDrainState`、`DrainOutput`、`AbandonPostStreamDrain`；
- `task.cpp` 中的递归 `DrainOperatorSuffix`（已替换为迭代式 `PushChunkThroughPipeline`）。
