# Engine Core + PostgreSQL Host Adapter 重构评审总结

- **评审范围**：分支 `refactor/core-host-adapter`（基线 `3cb520e` → 提交 `4317fd7` + 当前工作区未提交改动，共涉及 ~152 个文件，核心子系统代码约 2.3 万行）
- **核心目标**：以 **PostgreSQL 18+（引入原生 AIO / `read_stream`）** 为起点，面向 PG 18 → 19 → 20+ 长期演进，解除核心引擎对特定 PG 版本和散落 OID switch 的强耦合，降低后续演变为难以维护的“屎山”的风险。
- **重点评审维度**：类型系统、函数系统、表达式系统、PG 版本解耦有效性、以及是否存在过度设计。

---

## 1. 总体结论

**大方向正确且具备长期价值，无需推倒重来；但现状存在明显的“上游局部过度设计 + 下游改造未收口”的不对称问题，且查出 2 个高危内存安全（UAF）Bug。**

按长期防屎山价值划分：
- **约 70% 是真护城河（值得保留）**：4 层硬边界与 `check_layer_deps.sh` 门禁、`LogicalType`（16B POD + 能力位）+ `ExternalType` 透传、`PgScalarFunction` 通用 PG 函数兜底通道、`ExprProgram` 扁平字节码 + `MaskFrame` 短求值、`pg_compat.h` 版本兼容层。
- **约 30% 需要“做减法 + 收口”**：
  1. **减法（去掉无效或负收益抽象）**：生产未使用的 `FunctionSignature` 字符串注册/查找表、导致热路径逐行虚调用的 32 虚函数 `EvalBatchArena`、双份复制的 `NumericWideInt`、以及可下沉给 `PgScalarFunction` 的低频复杂 native kernel。
  2. **收口（消除新旧并存过渡态）**：`ColumnSchema` 同时背 4 套类型表示、`src/executor/` 残留的 100+ 处 OID switch、Projection 与 Filter 双字节码 VM 并存。

---

## 2. 架构取舍总览：真护城河 vs 过度设计/过渡态

| 模块 / 设计 | 判定 | 核心理由 |
|---|---|---|
| 4 层架构 + `libyaap_core.a` 0 PG 依赖 + `scripts/check_layer_deps.sh` | **值得保留（高价值）** | 将 PG AST/Catalog 变动锁死在 `src/adapter/postgres/`，优化器主体可脱离 PG 编译与单测，PG 18→19→20 升级爆炸半径极小 |
| `LogicalType` 16B POD + 能力位（`PassThrough`/`ByteHashEq`/`ByteOrderable`） | **值得保留（高价值）** | 用能力位替代散落 OID 判断，统一驱动 `PlanCapabilityValidator` 与 collation 安全校验 |
| `ExternalType` 透传 + `PgEdgeCodec` | **值得保留（高价值）** | 新增/未知 PG 类型（`enum`/`domain`/`name`/`jsonb` 等）只在边界适配一次，中间算子自动透传 |
| `PgScalarFunction`（DSA 序列化 + worker 重绑定 + `FunctionCallInvoke`） | **值得保留（高价值）** | 自动承接全部 parallel-safe / non-volatile PG 标量函数，随 PG 升级自动获得新函数与语义一致性 |
| `ExprProgram` 扁平步骤 + `MaskFrame` 短求值 | **值得保留（高价值）** | 替代旧 3,300 行 `ProjectOp` switch，支持跨 worker DSA 序列化与安全的 `CASE`/`COALESCE` 短路 |
| `src/adapter/postgres/compat/pg_compat.h` | **值得保留并扩展** | 已提前兼容 PG 19 的 `planner_hook`/`LWLock`/`PlannedStmt` 变化；后续应补充 `read_stream`/AIO 等底层接口 |
| `FunctionSignature::Matches` / `FindBySignature` / 签名笛卡尔积注册 | **过度设计（建议删）** | PG 已完成函数重载决议，全仓 `src/` 0 处调用 `FindBySignature`，纯属无人维护的死代码 |
| 32 虚函数的 `EvalBatchArena` + 700 行 `PipelineChunkArenaAdapter` | **过度设计（建议换 POD）** | 导致多个 kernel 在 `ForEachActiveRow` 内逐行虚函数调用，阻断内联与 SIMD；用 20 行 POD `BatchView` 即可零成本解耦 |
| 5,400 行全量手写 Native Kernels（含大量冷门 cast/string） | **局部偏重（建议裁剪）** | 热路径 kernel 必须保留，但低频文本解析/格式化/trim/replace 易与 PG 语义长期漂移，交给 `PgScalarFunction` 更省心 |
| `TypeRegistry` 给内置类型挂 `ext_handle` | **设计失衡（建议修正）** | 仅为了透传 PG OID/typmod 而污染内置 `LogicalType`，破坏 `LogicalType::operator==` 值语义 |
| `ColumnSchema` 4 套类型并存 + `src/executor/` 残留 OID switch | **未收口（需清理）** | `physical_seq_scan`、`translator_layout`、`yaap_opt_translator_filters` 仍有大量 OID switch，长期双轨维护成本高 |
| `ExprProgram` vs `FilterStep` 双表达式 VM 并存 | **未收口（建议评估统一）** | `BOOL_AND/OR/NOT`、`IS NULL`、`LIKE`、比较在两套 VM 中重复实现 |

---

## 3. 三大子系统详细评审

### 3.1 类型系统

**涉及主要文件**：
- `src/core/types/{physical_type,logical_type,external_type,decimal}.{hpp,cpp}`
- `src/adapter/postgres/types/{type_binder,pg_edge_codec}.{hpp,cpp}`
- `src/executor/engine/core/types.hpp`、`src/executor/engine/parallel/pipeline/pipeline_descriptor.hpp`

**核心问题**：
1. **类型表示“四世同堂”**：
   `pipeline_descriptor.hpp:114-125` 的 `ColumnSchema` 同时携带：
   - 原始 PG 字段（`type_oid` / `typmod` / `typlen` / `typbyval`）
   - 旧执行器枚举（`ColumnDecodeKind`）
   - 新核心类型（`LogicalType` + `PhysicalType` + `BatchVectorBank`）
   - 新边界编解码（`PgColumnCodecSpec` + `PgCodecKind`）
   再加上 `DeformDecodeKind` 与 `TdcColumnKind`，共 6 套枚举。导致 `physical_seq_scan.cpp:305-350, 425-490`、`translator_layout.cpp:262-345`、`yaap_opt_translator_exprs.cpp:1113-1159` 到处都是新旧互转和 OID 回退分支。
2. **`TypeRegistry` / `ext_handle` 语义被破坏**：
   `type_binder.cpp:114-168` 为 `NUMERICOID`、`VARCHAROID`、`BPCHAROID`、`REG*OID` 等**内置类型**也调用 `reg.RegisterExternal(...)` 挂载 `ext_handle`。
   - 由于 `LogicalType::operator==`（`logical_type.hpp:315-326`）比较 `ext_handle`，导致表扫描绑定出的 `DECIMAL(15,2)` 与核心层构造的 `LogicalType::Decimal(15,2)` 不相等。
   - `type_binder.cpp:116-118` 注册 `pg.numeric` 时硬编码 `PhysicalType::INT64`，与 `prec > 18` 时 `lt.physical_type == PhysicalType::INT128` 冲突。
3. **存储优化 hack 渗入 `LogicalType`**：
   `LogicalType::kFlagBpcharSingleByte`（`logical_type.hpp:45, 300-313`）将 `char(1)` 映射到 `BatchVectorBank::INT32`，导致 `yaap_opt_translator_exprs.cpp` 至少 5 处专门剥离该 flag 并插装 `kChar1ByteToStr`。该优化应归属物理布局/扫描编码层，而非逻辑类型层。
4. **`NumericWideInt` 完整双份复制**：
   `src/core/types/decimal.hpp`（239 行）与 `src/executor/engine/core/types.hpp:45-414` 几乎逐行拷贝了同一套 128-bit 整数实现，导致 `pg_edge_codec.cpp` 和 `physical_projection.cpp` 不得不通过 `ToCoreWide` / `ToPgWide` 拆位互转。

---

### 3.2 函数系统

**涉及主要文件**：
- `src/core/functions/{function_signature,scalar_function,bound_function,function_registry}.{hpp,cpp}`
- `src/core/functions/kernels/*.cpp`（约 5,400 行）
- `src/adapter/postgres/functions/{function_binder,pg_scalar_function}.{hpp,cpp}`、`native_function_mapping.inc`

**核心问题**：
1. **`FunctionSignature` 匹配体系为生产死代码**：
   - `function_signature.hpp:170-208` 与 `function_registry.cpp:79-89` 实现了 `FunctionSignature::Matches`（支持 `variadic_last`）、`FunctionHandle`、`entries_` 线性扫描、`FindBySignature`，各 kernel 文件末尾也写了大量签名注册（如 `cast_kernels.cpp:1593-1664`）。
   - 全仓 `src/` 没有任何生产代码调用 `FindBySignature()`（仅 `tests/yaap_core_unit.cpp:368-371` 调用 4 次）。生产路径全部使用 `NativeKernelId` 直接索引 `by_kernel_id_[]`。
   - 建议简化为以 `NativeKernelId` 为下标的轻量静态函数指针表，去除 `shared_ptr<ScalarFunction>` 与签名注册表。
2. **Adapter 侧的 `fmgroids.h` switch 是合理的，但 Native Kernel 边界偏宽**：
   - 将 `F_*` 宏收口到 `native_function_mapping.inc` + `function_binder.cpp` 是务实且稳定的做法（PG `fmgroids.h` 宏名跨版本高度稳定，且比字符串查表快且无歧义）。
   - 但 5,400 行手写 kernel 中，冷门类型转换（`cast_kernels.cpp` 1,666 行，含自实现字符串转数值/浮点格式化）与低频字符串函数（`btrim/ltrim/rtrim/replace`）长期存在与 PG 边界语义漂移的风险，建议只保留热路径算子，其余交由 `PgScalarFunction` 执行。
3. **`HostRuntimeBridge` 抽象偏厚**：
   `host_runtime_bridge.hpp` 仅含单个虚方法与全局静态指针，唯一实现是 `PgHostRuntimeBridge`。短期保留无大碍，但需警惕继续向其堆砌全局钩子。

---

### 3.3 表达式系统

**涉及主要文件**：
- `src/core/expression/{expression,eval_batch,expr_executor}.{hpp,cpp}`
- `src/executor/engine/parallel/pipeline/{physical_projection,yaap_opt_translator_exprs,yaap_opt_translator_filters,filter_eval}.cpp`

**核心问题**：
1. **热路径性能隐患：`EvalBatchArena` 虚函数调用进入逐行循环**：
   多处 kernel 未将列指针 hoist 到循环外，而在 `ForEachActiveRow` 内每行发起多次虚函数调用：
   - `control_kernels.cpp:67-86, 141-160, 196-205, 240-244`（`ReadBoolRow` → `arena.IsConstant()` + `arena.TryInt32Slot()`，`WriteOutBool` → `arena.EnsureInt32Slot()`）
   - `comparison_kernels.cpp:71-89`（`ExecuteScalarCmp` 慢路径及 `Int32CmpKernel` / `UInt32CmpKernel`）
   - `arithmetic_kernels.cpp:120-137, 214-227`（非 dense / 含常量二元运算、一元运算）
   - `expr_executor.cpp:476-515`（`WriteSingleRowFromFlat`）
   - **优化方向**：优先将 `EvalBatchArena` 替换为无虚函数的 POD `BatchView`（仅保存裸指针数组与计数/选择向量），或在各 kernel 循环前一次性取出裸指针。
2. **双 VM 并存**：
   Projection 使用 `yaap::core::ExprProgram`，而 Filter（`PhysicalFilter`、SeqScan filter、HashJoin 非等值条件）仍使用旧的 `FilterStepOp` / `FilterStep` / `filter_eval.cpp` + 1,590 行 `yaap_opt_translator_filters.cpp`（内含 38 处 OID 判断）。
3. **表达层胶水重复**：
   - `DECIMAL` 二元运算的 scale/precision 推导逻辑在 `function_binder.cpp:180-218` 与 `expression.cpp:173-215` 重复实现，后续极易改漏一处。
   - `BoundConstantExpression`（`expression.hpp:134-147`）同时维护 5 组 `has_xxx`/`xxx_value` 与冗余的 `logical_type`（基类已有 `return_type`），且 `query_binder.cpp:2520-2533` 对所有常量无条件调 `OidOutputFunctionCall` 转文本。可收敛为 `std::variant` + 延迟格式化。
   - 优化器合成的 `BoundFunctionExpression` 存在未填 `bound_fn` 的情况，迫使 `yaap_opt_translator_exprs.cpp:978-1007` 构造假 `BoundColumnRefExpression` 二次绑定。

---

## 4. 必须立即修复的 Bug 清单

### [P0 / 高危] Bug 1：`TypeBinder::TryBindType` Syscache Use-After-Free
- **位置**：`src/adapter/postgres/types/type_binder.cpp:82-87`
- **现象**：第 82 行调用 `ReleaseSysCache(tp);` 后，第 87 行仍解引用 `tform->typcollation`（`tform` 指向已释放的 `HeapTuple` 缓存）。
- **修复**：在 `ReleaseSysCache(tp)` 之前先提取 `const Oid typcollation = tform->typcollation;`。

### [P0 / 高危] Bug 2：`PgScalarFunction` 的 `FmgrInfo` 绑定在每批被 `Reset` 的 `scratch_mcxt` 上（UAF）
- **位置**：`src/executor/engine/parallel/pipeline/physical_projection.cpp:833, 874` 与 `src/adapter/postgres/functions/pg_scalar_function.cpp:156, 247, 353, 485`
- **现象**：
  1. `PhysicalProjection::GetOperatorState` 调用 `st->local_program.ResolveBindings(nullptr, st->scratch_mcxt)`，使 `fmgr_info_cxt` 将 `flinfo_.fn_mcxt` 指向 `st->scratch_mcxt`。
  2. `ExecuteInPlace` 又把同一个 `op_state.scratch_mcxt` 作为 `host_scratch_context` 传给 `PgScalarFunction::Execute`，后者在每个 batch 结束时调用 `MemoryContextReset(scratch_mcxt)`。
  3. 任何在 `fcinfo->flinfo->fn_extra` / `fn_mcxt` 中缓存执行期状态的 PG 函数（正则、JSONB、多态数组函数、PL/pgSQL 等），从第二个 chunk 起都会解引用已释放内存。
- **修复**：`ResolveBindings` 改传与算子同生命周期、不会被每批 reset 的 `st->buf_mcxt`（或独立 `bind_mcxt`）。

### [P1 / 中危] Bug 3：`PgScalarFunction::Execute` 误清 `CurrentMemoryContext` 与 `PG_TRY` 缺少 `volatile`
- **位置**：`src/adapter/postgres/functions/pg_scalar_function.cpp:186-188, 218, 311, 440`
- **现象**：
  1. 当 `ctx.host_scratch_context == nullptr` 时回退到 `scratch_mcxt = CurrentMemoryContext`，随后却无条件执行 `MemoryContextReset(scratch_mcxt)`，会直接清空调用方活跃内存上下文。
  2. `old_mcxt` 在 `PG_CATCH()` 中被使用但未声明为 `volatile`（`-O2` 下跨 `siglongjmp` 属于未定义行为）。
  3. 同一文件内三段 ~70 行的 `PG_TRY { try { ... } catch ... } PG_CATCH` 样板代码高度重复，易维护漂移。
- **修复**：禁止对借用的 `CurrentMemoryContext` 调用 `MemoryContextReset`（或要求 `host_scratch_context` 非空）；给 `old_mcxt` 加 `volatile`；抽成统一的 `InvokePgWithGuard` 模板 helper。

### [P1 / 中危] Bug 4：`NUMERIC(p>18)` 注册元数据冲突与 `LogicalType::operator==` 失效
- **位置**：`src/adapter/postgres/types/type_binder.cpp:114-121`、`src/core/types/logical_type.hpp:315-326`
- **现象**：`NUMERIC(p, s)` 在 `p > 18` 时 `lt.physical_type == INT128`，但 `RegisterExternal` 固定写入 `PhysicalType::INT64`；同时内置类型携带 `ext_handle` 破坏了 `LogicalType` 的值相等语义。
- **修复**：`TypeRegistry` 仅用于 `LogicalTypeId::EXTERNAL`；内置类型的 PG OID/typmod 直接保存在 adapter 侧 `TypeBindResult::codec` 中。

---

## 5. 面向 PG 18 → 19 → 20+ 演进的关注点

跨 PG 大版本维护时，内置类型 OID 和 `F_*` 宏名反而相对稳定；**真正高频变动的兼容风险区**主要在以下 4 块：

1. **Hook / DSM / LWLock / `PlannedStmt`**（`src/adapter/postgres/compat/pg_compat.h` 已前瞻性覆盖 PG 19 变更，继续保持）。
2. **ParseTree / `Query` / Catalog 结构**（已成功隔离在 `src/adapter/postgres/` 内，保持门禁即可）。
3. **PG 18+ `read_stream` 与 AIO 接口**（`physical_seq_scan_read_stream.cpp`、`physical_seq_scan.cpp`）：PG 18 为首版 AIO，后续 19/20 演进概率高，建议逐步把 `read_stream` 创建/重置/销毁薄封装进 `compat/`。
4. **`TupleDesc` / `CompactAttribute` / LLVM JIT Deform 与手写 `NumericData` 位布局**（`llvmjit_deform_datachunk.cpp`、`executor/engine/core/types.hpp:416-518`）：大版本升级 PG 或 LLVM 时最容易触发 ABI/布局偏移问题，需纳入重点回归测试并尽量集中隔离。

---

## 6. 建议的后续收敛路线（按投入产出比排序）

- **Phase A（立刻执行，低成本高收益）**
  1. 修复第 4 节全部 4 个 Bug（重点是 2 个 UAF 和 `volatile old_mcxt`）。
  2. 消除 `src/executor/engine/core/types.hpp` 中重复的 `NumericWideInt` 定义，全仓统一使用 `yaap::core::NumericWideInt`。
  3. 合并 `function_binder.cpp` 与 `expression.cpp` 中重复的 `DECIMAL` 结果精度/scale 推导函数。
- **Phase B（性能与减法）**
  1. 用 POD `BatchView` 替代 32 虚函数的 `EvalBatchArena`（或在所有 kernel 循环外 hoist 裸指针），消灭逐行虚调用并削减 `physical_projection.cpp` ~600 行适配器代码。
  2. 删除生产未使用的 `FunctionSignature::Matches` / `FindBySignature` 与笛卡尔积签名注册，收敛为 `NativeKernelId` 静态函数表。
  3. 盘点 `cast_kernels.cpp` 与 `string_kernels.cpp`，评估将低频、高语义漂移风险的函数下沉至 `PgScalarFunction`。
- **Phase C（执行层收口）**
  1. 收敛 `ColumnSchema` 为 `LogicalType + PgColumnCodecSpec`，逐步清除 `physical_seq_scan.cpp`、`translator_layout.cpp`、`yaap_opt_translator_exprs.cpp` 中的剩余 OID switch 与冗余 `ColumnDecodeKind`。
  2. 评估将复杂 `PhysicalFilter` 表达式并入 `ExprProgram`（仅保留最热的列-常量简单 scan qual 快速路径），结束双表达式 VM 并存状态。
  3. 将 `read_stream` / `TupleDesc` 版本敏感调用逐步归拢到 `src/adapter/postgres/compat/`。
