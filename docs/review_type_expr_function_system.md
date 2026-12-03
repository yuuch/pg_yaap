# 类型 / 表达式 / 函数系统结构 Review（v3）

> Review 日期：2026-12-02（v1）/ 2026-12-03（v2：架构约定；v3：对齐 PG planner 的等价类 / opfamily 模型）  
> 范围：`src/core/types/`、`src/core/functions/`、`src/core/expression/`、`src/adapter/postgres/types/`、`src/adapter/postgres/functions/`、`src/adapter/postgres/binding/query_binder.cpp` 中合成表达式部分、`src/core/optimizer/`（谓词传播、去相关）中合成表达式的规则，以及 `src/executor/engine/parallel/pipeline/yaap_opt_translator_exprs.cpp` 的表达式 lowering。  
> 本文档只给问题与解决思路，不包含代码实现。

---

## 0. 架构约定

后续所有问题与修改方向均以以下约定为准。

### 0.1 阶段划分

```mermaid
flowchart LR
    PG["PG parse / analyze<br/>（语义的唯一来源）"] --> A["Bind<br/>QueryBinder + FunctionBinder"]
    A --> B["Optimize<br/>类型保持的改写"]
    B --> C["Specialize<br/>yaap_opt_translator lowering"]
    C --> D["Link<br/>ExprProgram::ResolveBindings（每进程）"]
```

| 阶段 | 职责 | 约束 |
|---|---|---|
| **PG analyze** | 决定语义：隐式 cast、运算符 / 函数 oid、结果类型与 typmod | 语义的唯一权威 |
| **Bind** | 把 PG 已决定的结果**翻译**为 core 表达式：确定所有 `LogicalType`、插入所有 cast、选定 kernel（`BoundFunction`）、确定返回类型；同时记录比较运算符的**比较族标签**（见 0.4） | 结束时表达式树必须**完全绑定**；绑定失败 → `UnsupportedQueryException`，在注册前留在 PG |
| **Optimize** | 选择最佳执行路径（下推、谓词传播、去相关、join 顺序、CSE…） | **不改变任何表达式 / 列的类型，不做类型提升**；唯一例外是成对插入的压缩 / 解压 cast（对外类型不变）。新造表达式只能复用已绑定函数或在同一比较族内选择（见 0.4）；做不到就放弃该改写，不允许留下半绑定节点 |
| **Specialize** | 按物理布局做选择：slot / bank 分配、常量操作数变体、`select_fn` 快路径、物理表示适配（单字节 BPCHAR → 字符串，仍以 cast kernel 形式存在） | 不做语义决策，不推导类型；只读取 Bind 阶段已定的 `return_type`；判定依据是类型元数据，而不是函数名字符串 |
| **Link** | worker 中把 `BoundFunction` 解析为函数指针 / host rebind | 纯机械 |

### 0.2 只服务 PostgreSQL

- 项目只面向 PG，**不做通用的多前端重载解析框架**。语义以 PG analyze 的结果为准，core 不自行推导"隐式类型提升"。
- `src/core/` 仍保持不引入 PG 头文件（现有 Invariant 2 与 `check_layer_deps.sh` 不变），但**不需要为"其他宿主"做额外的抽象**：能写成具体实现的地方不必做成虚接口 / 通用框架。

### 0.3 物理表示转换不单独建模

单字节 BPCHAR（INT8 bank）与字符串之间的转换继续作为 cast kernel（`kChar1ByteToStr`）存在，可在 Specialize 阶段插入；触发条件必须基于类型元数据（`IsSingleByteChar()` + bank 类型），不得依赖 `function_name`。

### 0.4 参照模型：PG planner 如何在优化阶段处理类型

PG planner **不会**为了优化引入改变语义的类型 cast。具体做法：

| PG 机制 | 做法 | 对我们的启示 |
|---|---|---|
| 谓词传播：EquivalenceClass（`equivclass.c`） | 只有 mergejoinable 的 `=` 才进入 EC；EC 记录 btree opfamily（`ec_opfamilies`）与 collation（`ec_collation`），不同 opfamily / collation 不合并。派生 `a = 5` 时用 `select_equality_operator()` 在同一 opfamily 内找跨类型运算符（如 `integer_ops` 的 `int84eq`、`datetime_ops` 的 `date_eq_timestamp`）；**找不到就标记 `ec_broken`，退回原始条件，不插 cast** | 谓词传播只能在同一"比较族"内推导；推导失败放弃 |
| EC 成员 | 成员是**表达式**，parser 插入的 cast 已在其中（如 `num_col = float_col` 在 parser 阶段已变为 `num_col::float8 = float_col`）；`numeric_ops` 与 `float_ops` 是不同 opfamily，不会出现在同一 EC | 合成时不需要、也不应该再做 numeric↔float 之类的提升 |
| 子查询上拉（`pull_up_sublinks`） | 只把 EXISTS / IN(ANY) 转为 semi/anti join；IN 的比较运算符在 parser 阶段已选好，上拉时只把 Param 替换成子查询输出 Var，**运算符原样复用**；相关标量子查询不做通用去相关（保留 SubPlan） | 我们的通用去相关比 PG 激进，合成的等值必须复用原表达式的运算符或同族运算符，并处理 NULL / collation 语义 |
| 谓词证明（`predtest.c`） | 同样只在 btree opfamily 策略矩阵内找跨类型运算符，找不到就不证明 | 同上 |
| planner 中出现的"类型操作" | 仅限：二进制兼容的 `RelabelType`（如 varchar/text，不改变表示）、对已有 cast 的常量折叠、内联 SQL 函数带来的已定型表达式 | 允许的范围：同表示的重标记与常量折叠 |

由此在 core 引入**比较族（comparison family）**概念：

- Bind 阶段，adapter 为每个等值 / 排序比较的 `BoundFunction` 记录一个比较族标签：来源于 PG 运算符所属的 btree opfamily（core 中是一个不透明 id，不含 PG Oid 语义），以及是否 mergejoinable / hashjoinable；collation 继续由 `collation_tag` + 能力位表达。
- 同一比较族内的跨类型比较需要有对应的原生 kernel（或与该 PG 运算符语义等价、且无环境依赖的 cast 组合，例如 date→timestamp）；date ↔ timestamptz 这类依赖时区的组合必须带 `kFuncEnvDepTimezone`。
- 优化器的谓词传播、去相关、join 条件合成全部以比较族为准，不再按 `function_name == "="` 识别等值。

---

## 1. 现状亮点（保持）

| 模块 | 亮点 |
|---|---|
| `LogicalType` | 16B trivially-copyable POD，可直接进 DSA；能力位 + `collation_tag` 把 collation 语义抽象掉 |
| `TypeRegistry` | 查询级 External / Nested 类型 handle 分配，带去重 |
| `FunctionRegistry` kernel 表 | `NativeKernelId` + FNV hash + canonical name 三重校验；`KernelBindData` 强类型参数 |
| `BoundFunction` | NATIVE / HOST_ADAPTER 双 provider；host 侧 payload 在 worker 端 rebind |
| `ExprProgram` | 扁平 step，可序列化部分与进程本地 `resolved_funcs` 分离；CASE/COALESCE 用 mask step；Filter 有 `select_fn` 快路径 |
| 分层 | `scripts/check_layer_deps.sh` 通过 |

---

## 2. 【P0】绑定没有在 optimizer 之前结束（违反 0.1）

### 2.1 合成表达式允许"半绑定"

- `MakeBoundComparison` / `MakeBoundBinaryArith`（`core/expression/expression.cpp` L722-770）解析失败时不报错，返回 `bound_fn` 无效、只有 `function_name` 的节点。
- `yaap_opt_translator_nodes_join.cpp` L671 / L1114 直接构造 `BoundFunctionExpression("=")` 未绑定节点。
- 调用方分布：
  - Bind：`query_binder.cpp` L3974（join 等值）、L4484（`/` 合成）
  - Optimize：`decorrelate_rewrite_utils.cpp` L110-227、`decorrelate_dependent_join.cpp` L757 / L1127、`predicate_propagation.cpp` L401 / L466 / L523

**思路**
- `MakeBound*` 改为"要么完全绑定，要么失败"：
  - Bind 阶段调用方失败 → 抛 `UnsupportedQueryException`（注册前留在 PG）；
  - Optimize 阶段调用方失败 → **放弃该改写**（不生成该谓词 / 不做该去相关变换）。
- translator 中不再构造任何语义表达式；join 等值条件应在 Bind / Optimize 阶段就是绑定好的表达式。
- 在优化器出口（或 `PlanCapabilityValidator`）加全树校验：所有 `BOUND_FUNCTION` / `BOUND_CAST` 节点必须 `bound_fn.IsValid()`（结构性控制函数以枚举白名单豁免）。

### 2.2 translator 重新绑定、重新推导类型

- `yaap_opt_translator_exprs.cpp` L1084-1115：对比较 / 算术按名字调用 `TryResolve*Binding` 重新选 kernel、插 cast。
- 同文件 L1359-1402 `InferOptimizerExprType`：按 `function_name`（`"~~"`、`"like"`、`"coalesce"`、`"prefix_slice"`…）重新推导返回类型；算术再次调用 `TryResolveBinaryArithBinding` 推类型。
- executor / adapter / core 中按 `function_name ==` / `canonical_name ==` 分发约 **76 处**。

**思路**
- translator 只读 `expr->return_type` 与 `bound_fn`，删除 `InferOptimizerExprType` 中按名字推类型的分支，以及 lowering 中的 `TryResolve*Binding` 调用。
- `prefix_slice`、`like` 系列等在 Bind 阶段就绑定为具体 `NativeKernelId`；结构性控制函数（coalesce / is_null / and / or / not）用 kernel id 或枚举判别。
- 单字节 BPCHAR 适配（`kChar1ByteToStr`）保留在 translator，但改为"操作数 bank 是 INT8 且类型是 BPCHAR，而 kernel 需要字符串 bank"的统一元数据判定，集中在一个函数里。
- 增加 lint（可并入 `check_layer_deps.sh`），禁止 `src/executor/` 中出现 `function_name ==` 形式的语义分发。

### 2.3 结果类型依赖表达式树形

- `ComputeDecimalBinaryResultType`（`expression.cpp` L440-466）的除法结果 scale 取决于 `has_const_operand`；`function_binder.cpp` 的 `ResolveNumericBinOpResultType` 与 translator 都会调用。
- optimizer 常量折叠 / 下推后树形改变，translator 再推一次就可能与 Bind 结果不同。

**思路**
- 结果类型只在 Bind 阶段算一次并写入 `return_type`，之后任何阶段不得重算（与 2.2 同步完成）。
- 若仍需对常量操作数收紧精度，在 Bind 阶段把常量自身的 precision/scale 收紧，使结果类型只是输入类型的函数。

---

## 3. 【P0】cast / 类型提升规则多份实现，且模型与 PG 不一致

### 3.1 现状

| 位置 | 内容 | 问题 |
|---|---|---|
| `expression.cpp` `PromoteIntTypes` / `TrySelectImplicitCastKernel`（L12-60） | 合成表达式的公共类型与隐式 cast | 自行做类型提升，PG planner 不会这样做；不满足交换律 |
| `expression.cpp` `TryResolveComparisonBinding` / `TryResolveBinaryArithBinding`（L468-720） | 按符号选 kernel | 与 adapter 宏表重复 |
| `function_binder.cpp` `MakeExplicitCast`（L186-257） | 显式 cast kernel 选择 | 与上面的隐式规则覆盖范围不同；逻辑与 PG 无关却在 adapter |
| `function_binder.cpp` `YAAP_NATIVE_BIN/CMP` + `native_function_mapping.inc` | PG fmgr oid → kernel + work type | 合理（这就是"翻译 PG 结果"），保留 |
| `function_registry.cpp` `RegisterOverload` / `ResolveOverload` | 通用重载表 | 生产路径无调用方，只有单测使用 |

### 3.2 思路

1. **删除通用重载表**：`RegisterOverload` / `ResolveOverload` / `FunctionOverloadEntry` 及各 kernel 文件中的注册调用一并删除（PG 已做重载解析，我们只需要 oid → kernel 映射）。单测改为直接测 oid 映射与 kernel。
2. **core 只保留一张 cast kernel 表**（如 `core/functions/cast_rules`）：`GetCastKernel(src, dst) -> {NativeKernelId, KernelBindData}`，**只用于翻译 PG 树中已有的 cast 节点**（`FuncExpr` cast 函数 / `RelabelType` / `CoerceViaIO`）以及 Bind 阶段为窄签名 kernel 补的等价 cast（如 `int24pl` 把 int2 提升到 int4）。`MakeExplicitCast` 的规则迁入此表，adapter 只调用。
3. **删除 core 中的隐式类型提升**（`PromoteIntTypes` / `TrySelectImplicitCastKernel` / `TryResolve*Binding`），替换为一个**比较族内选择接口**（服务 optimizer / binder 合成的 `=`、`<>`、`<`、`<=`、`>`、`>=`、IS [NOT] DISTINCT FROM，以及 AND/OR/NOT、IS [NOT] NULL 这类结构性函数）：
   - 优先**复用**来源表达式已绑定的 `BoundFunction`（例如由 `a = b`、`b = 5` 推 `a = 5`，若 `a` 与 `b` 类型一致，直接复用原比较）；
   - 两侧类型相同 → 选该类型在其比较族中的 kernel；
   - 两侧类型不同但属于同一比较族，且存在对应跨类型 kernel（或语义等价、环境依赖已标注的 cast 组合）→ 选之；
   - 其他情况 → 失败（Bind 侧报 Unsupported，Optimize 侧放弃改写）。**不做任何跨族提升**（numeric↔float、int↔numeric 等都不在此列）。
4. 算术合成（目前只有去相关里 limit + offset 的整数 `+`、binder 里的 `/`）不走通用推导：
   - limit/offset 两侧在 Bind 阶段已是 BIGINT，直接选 `kAddI64Checked`；
   - binder 合成 `/` 的结果类型取 PG 原节点的结果类型（见 §4.7）。
5. `native_function_mapping.inc` 宏中的 work type / cast 决策改为调用第 2 步的 cast 表；宏额外输出比较族标签（来自 PG 运算符的 btree opfamily）。

---

## 4. 【P1】合成路径上的潜在正确性问题

> 生产路径上 PG 已插好 cast；以下问题出现在 optimizer / binder 合成表达式时，需先补用例确认。v3 修复方向统一为"同族选择或放弃"，不再做类型提升。

| # | 场景 | 当前行为 | PG planner 行为 | 修复方向 |
|---|---|---|---|---|
| 4.1 | `DATE` vs `TIMESTAMP` 合成比较 | 取左侧 DATE，选 `kCmpI32`，右侧 int64 被当 int32 读 | 同属 `datetime_ops`，用跨类型运算符 `date_eq_timestamp` 等，不插 cast | 同族：提供 date↔timestamp 跨类型比较 kernel，或使用语义等价的 `kCastDateToTimestamp` + `kCmpI64`；date↔timestamptz 需标注时区依赖 |
| 4.2 | `DECIMAL` 与 `DOUBLE` 合成算术 / 比较 | 取 DECIMAL，double 不 cast，`kAddDec`/`kCmpDec` 收到 double | 不同 opfamily，不会出现在同一 EC；parser 已在原树中插 cast | **放弃改写**（不提升） |
| 4.3 | `HUGEINT` 参与合成 | cast 到 `Decimal(18,0)` 可能溢出 | PG 无此类型（仅内部累加器） | 拒绝 / 放弃 |
| 4.4 | 不同 scale 的 DECIMAL 合成比较 | 不插 rescale，签名记为 `{common, common}` 与实际操作数不一致 | 同属 `numeric_ops`，numeric 比较按值 | 同族同类型：`kCmpDec` 签名记录真实操作数类型，kernel 按操作数 scale 对齐（需确认 kernel 已如此） |
| 4.5 | `UINTEGER`(OID) 与其他整数混合 | `PromoteIntTypes` 落到 `return a`，结果依赖参数顺序 | oid 属 `oid_ops`，与 `integer_ops` 不同族 | 放弃改写 |
| 4.6 | `MakeExplicitCast` 同 id 直接返回 child | 不同 handle 的 EXTERNAL、不同 collation 的 VARCHAR、不同长度的 BPCHAR 静默视为无需 cast | 分别是不同类型 / 有长度强制 / collation 不同 | 用 `SameLogicalKind` + traits 判定；EXTERNAL 不同 handle 走 host cast 或报 Unsupported；BPCHAR 长度强制按 PG 处理或报 Unsupported |
| 4.7 | `query_binder.cpp` L4484 合成 `/` | 结果类型由 core 自推（含 `has_const` 启发式） | — | 合成时以 PG 原节点的结果类型为准（Bind 阶段可拿到），core 只校验可执行 |

测试：`tests/yaap_core_unit.cpp` 为比较族选择接口补 4.1-4.6 单测（同族成功 / 跨族失败）；`sql/` 补能触发谓词传播 / 去相关合成的回归（如 date 列与 timestamp 列等值 join 后带常量过滤、numeric 列与 float 列混合条件）。

---

## 5. 【P0】优化器合成规则与 PG 等价类模型的差距

### 5.1 谓词传播（`core/optimizer/optimizer/predicate_propagation.cpp`）

| # | 问题 | 位置 | PG 对照 | 思路 |
|---|---|---|---|---|
| 5.1.1 | 等值识别只看 `function_name == "="`，任何名为 `=` 的函数（包括 host 侧非 mergejoinable 的 PG `=`，如几何类型按面积比较的 `=`）都会被当作等价关系参与传递推导 | L34-40 `IsEqualityPredicate` | 只有 mergejoinable 且属于 btree opfamily 的 `=` 才进 EC | 改为检查 `bound_fn` 的比较族标签 + `CmpKind::EQ` + mergejoinable |
| 5.1.2 | 等价类合并不检查比较族与 collation：`a = b`（C collation）与 `b = c`（nondeterministic collation）会被合并并推出 `a = c` | L258-305 类构建 | 不同 opfamily / collation 不合并 | 类以（比较族, collation）为 key 分开维护 |
| 5.1.3 | OR 分支派生时，新列引用的类型直接取**常量的类型**（`constant->return_type`），而不是列自身类型；若常量与列类型 / scale 不同（例如 decimal 常量 scale 与列不同），等于优化器改了列的类型 | L390-401 | 列类型不变，运算符在族内选 | 列引用类型必须取列的真实类型（从计划输出列获取）；运算符复用原比较的 `bound_fn`；取不到列类型则放弃 |
| 5.1.4 | 等价类派生 `col = const` / `col = col` 时，列类型缺失就回退为常量类型 | L445-449、L509-510 | — | 同上：取不到真实类型即放弃派生 |
| 5.1.5 | 派生条件调用 `MakeBoundComparison` 重新解析，而非复用类中已有比较的绑定 | L401、L466、L523 | `select_equality_operator` 在 EC 的 opfamily 内选择 | 走 §3.2-3 的族内选择接口，优先复用 |

### 5.2 去相关（`core/optimizer/planner/decorrelate_*.cpp`）

| # | 问题 | 位置 | 思路 |
|---|---|---|---|
| 5.2.1 | 外层相关表达式与内层 group key / delim 列之间合成的条件是普通 `=`；相关值为 NULL 时，`=` 结果为 NULL，会把本应匹配的 NULL 分组丢掉（DuckDB 在此使用 IS NOT DISTINCT FROM） | `decorrelate_dependent_join.cpp` L757、L1127；`decorrelate_rewrite_utils.cpp` L174、L227 | 对"相关列 ↔ 其 delim 副本"这类**同一表达式的拷贝**之间的连接条件，使用 `CmpKind::IS_NOT_DISTINCT`；从原查询抽取出来的用户等值条件（`ExtractDecorrelatedEquality`）保持原运算符语义（复用原 `bound_fn`），不得改成 IS NOT DISTINCT |
| 5.2.2 | 合成等值不检查 collation / 能力位：对 nondeterministic collation 的 text、不可按字节判等的 EXTERNAL 类型，按字节比较的 kernel 语义错误 | 同上 | 相关列副本之间的比较要求类型 `SupportsByteHashEq()`（或有族内 host 等值函数）；否则放弃该去相关改写，整条查询按现有规则留在 PG 或保留原形态 |
| 5.2.3 | `ExtractDecorrelatedEquality` 抽取出 inner / outer 两侧后，用 `MakeBoundComparison("=")` 重建，而不是复用原比较的绑定；若原比较是跨类型同族运算符或带 cast，可能被重新解析成不同语义 | `decorrelate_rewrite_utils.cpp` L170-176、L224-228 | 重建时复用原 `BoundFunctionExpression` 的 `bound_fn`，只替换子节点 |
| 5.2.4 | 去相关合成的列引用类型取自 `outer_expr->return_type`（如 L1126 `out_type`），对 setop 输出列应以 setop 的输出类型为准 | `decorrelate_dependent_join.cpp` L1126-1133 | 列引用类型取计划输出列的真实类型；与外层类型不一致时按族内规则处理或放弃 |

---

## 6. 【P1】NUMERIC 默认 scale 与文档不一致

- AGENTS.md 写 `kDefaultNumericScale / DEFAULT_NUMERIC_SCALE = 2`；`core/types/decimal.hpp:12` 实为 `3`；`LogicalType::Decimal()` 默认 `(18, 3)`。
- executor 多处用 `LogicalType::Decimal()` 仅为了取 PG type oid。

**思路**：确认真实意图后统一常量与文档；`Decimal()` 默认参数引用 `kDefaultNumericScale`；只取 oid 的调用改为按 `LogicalTypeId::DECIMAL` 查询。

---

## 7. 【P2】函数系统细节

| # | 问题 | 位置 | 思路 |
|---|---|---|---|
| 7.1 | `BoundFunctionExpression` 有 `function_name`、`bound_fn.canonical_name`、`bound_fn.signature.name` 三个名字，`Equals`/`Hash` 同时比较 `function_name` 与 `bound_fn`；合成路径与 adapter 路径名字可能不同，导致 CSE 判不等 | `expression.hpp` L149-177；`expression.cpp` L209-243 | 名字只留一份用于显示；绑定后等价性只看 `bound_fn` + children（§2 完成后才可靠） |
| 7.2 | `BoundFunction` 缺少比较族标签与 mergejoinable / hashjoinable 属性，优化器只能按名字识别 | `bound_function.hpp`；`function_signature.hpp` `FunctionProperties` | 新增比较族 id 与 join 能力位（§0.4），由 adapter 在 Bind 时填充，并随 `SerializedFunctionBinding` 序列化（如需） |
| 7.3 | `KernelBindData` 中 `sub_op` 与 `i32` 冗余存同一值，均参与 `Hash`/`==` | `function_signature.hpp` L215-305 | 每种 `BindDataKind` 约定唯一字段 |
| 7.4 | 新增 kernel 需同时改 `NativeKernelId`、注册、映射表 | `function_signature.hpp` L37-169 | 用 X-macro 单点定义 id + canonical name |
| 7.5 | host 函数 `deterministic = (provolatile == IMMUTABLE)`，STABLE 被视为不确定，影响 CSE | `function_binder.cpp` L340 | 引入 `Volatility` 三态（IMMUTABLE / STABLE / VOLATILE），直接对应 PG `provolatile` |
| 7.6 | `HostScalarFunction` 无 Select 快路径 | `scalar_function.hpp` | 低优先级；可提供基于 Execute 的默认 Select |

---

## 8. 【P2】聚合函数系统

- `BoundAggregateFunction::IsSum()/IsAvg()/...` 为字符串比较（`aggregate_function.hpp` L44-50），binder / validator / translator 多处据此分发。
- `AggregateFunction` 只有单个 `arg_type_id`；`AggUpdateFn` 逐行 `const void *` 回调未向量化；`is_generic_callback` 语义不清。
- 聚合返回类型（如 `sum(numeric)`、`avg(int)`）应由 PG `Aggref.aggtype` 决定（§0.1），需检查 `AggregateRegistry::Resolve` 是否自推返回类型（待确认）。

**思路**：聚合以 PG `aggfnoid` → `AggregateKernelId` 映射（与标量 oid → kernel 同构），`IsSum()` 等改枚举；返回类型取 PG 结果；update / combine / finalize 批量化；明确"在 operator 内部特化"的聚合清单并收敛判断。

---

## 9. 【P2】表达式节点冗余与死代码

| # | 问题 | 位置 | 思路 |
|---|---|---|---|
| 9.1 | `ExpressionType::BOUND_COMPARISON` 无构造点，join-order 中对其判断是死分支 | `expression.hpp` L29；`join_order_filter_info.cpp`、`join_order_optimizer.cpp` | 删除该枚举；优化器识别等值条件改为看比较族标签 + `CmpKind`（提供 `IsEquiComparison(expr)` 工具函数，谓词传播 / join order / 去相关共用） |
| 9.2 | `BoundConstantExpression` 保留 text 构造路径，常量语义依赖字符串 | `expression.hpp` L130-137 | Bind 阶段把 PG `Const` 转为强类型 `Value`；text 只用于 EXPLAIN |
| 9.3 | `BoundCastExpression::try_cast` 全仓从未为 true | `expression.hpp` L238-261 | 删除（PG 无 TRY_CAST 语义） |
| 9.4 | 核心表达式类在 `namespace yaap`，类型 / 函数在 `yaap::core`，文件却都在 `src/core/` | `expression.hpp` | 统一命名空间 |

---

## 10. 【P2】执行侧接口

| # | 问题 | 位置 | 思路 |
|---|---|---|---|
| 10.1 | `EvalBatchArena` 约 50 个纯虚函数，只有 `PipelineChunkArenaAdapter` 一个实现 | `eval_batch.hpp` L60-129；`pipeline_expr_eval.cpp` L41 | 按 0.2 去虚化：改为具体类或模板，按 bank 类型用 `EnsureSlot<T>` / `TrySlot<T>` 合并同构方法 |
| 10.2 | `EvalCtx` 中 `void *host_scratch_context / host_exec_state` 无类型 | `eval_batch.hpp` L131-137 | 用前向声明的不透明 struct 代替 `void *` |
| 10.3 | `SerializedFunctionBinding` 内联 16 个 `LogicalType`（每 binding ~300B） | `expr_executor.hpp` L57-73 | 参数类型改为 offset + len 存入程序级数组 |
| 10.4 | `StepOperand.slot` 为 `uint8_t`，单程序上限 256 slot | `expr_executor.hpp` L19-26 | 评估宽表 / 大 CASE 是否触顶；超限在编译期报 Unsupported |
| 10.5 | `BoundExprDesc.output_scale` 与 `out.type.scale` 重复，且除定义外无读写 | `expr_executor.hpp` L93-99 | 删除 |

---

## 11. 【P3】类型系统细节

| # | 问题 | 位置 | 思路 |
|---|---|---|---|
| 11.1 | `LogicalType::operator==` 忽略 collation / flags / caps，只有 `ExactEquals` 全比较；调用方易用错 | `logical_type.hpp` L406-421 | 明确约定；比较族选择与等价类合并必须同时比较 collation；必要时重命名 `==` |
| 11.2 | `TINYINT` 同时承担 PG `"char"` 语义，`IsSingleByteChar()` 对 TINYINT 也为 true | `logical_type.hpp` L386-390；`type_binder.cpp` L84 | `"char"` 属 PG `char_ops` 族，与整数族不同；比较族标签自然隔离，cast 表中不提供 `"char"` ↔ 整数的隐式路径 |
| 11.3 | `UINTEGER` 仅服务 OID，却被 `IsIntegral()` 包含 | `logical_type.hpp` L360-363 | OID 属 `oid_ops` 族；删除隐式提升后此问题主要剩命名歧义，可改为 External(UINT32) 与 reg* 统一 |
| 11.4 | `BPCHAR` 的 `fixed_byte_len` 参与 `==`，`char(5)` 与 `char(10)` 被视为不同类型 | `logical_type.hpp` L412 | 长度视为 typmod，不参与"同类"判定（PG `bpchar_ops` 同族同类型）；比较按 bpchar 语义忽略尾随空格 |
| 11.5 | LIST / STRUCT / ARRAY 已定义但执行侧基本未支持 | `external_type.hpp` | 在 `PlanCapabilityValidator` 明确拒绝；文档标注 WIP |
| 11.6 | `TIMETZ` 在 `IsDateOrTimestamp()` 中，但默认不可按字节排序 | `logical_type.hpp` L372-377 | 移出该谓词，或调用方显式检查能力位 |

---

## 12. 推进顺序

```mermaid
flowchart LR
    A["比较族标签 + cast 表<br/>（§0.4、§3.2、§7.2）"] --> B["族内选择接口替换隐式提升<br/>MakeBound* 只允许完全绑定（§2.1、§3.2）"]
    B --> C["谓词传播 / 去相关按族改造<br/>（§5）"]
    C --> D["translator 去语义化<br/>（§2.2、§2.3）"]
    D --> E["补用例与修复<br/>（§4、§6）"]
    E --> F["删除重载表与死代码<br/>（§3.2-1、§9、§10.5）"]
    F --> G["聚合 oid 映射 + 批量化（§8）"]
    G --> H["其他清理（§7、§10、§11）"]
```

| 阶段 | 内容 | 风险 |
|---|---|---|
| 1 | adapter 在 Bind 时为比较记录比较族标签；建 cast 表（行为等价迁移） | 低 |
| 2 | 族内选择接口替换 `PromoteIntTypes` / `TryResolve*Binding`；`MakeBound*` 失败语义调整；出口全树绑定校验 | 中：部分合成会改为放弃，少量优化机会消失 |
| 3 | 谓词传播按（比较族, collation）分类、复用绑定、列类型取真实类型；去相关用 IS NOT DISTINCT 连接相关副本、检查判等能力 | 中高：直接影响 TPC-H 计划与正确性，需逐条对比 EXPLAIN 与结果 |
| 4 | translator 删除重绑定与类型推导；加 executor 字符串分发 lint | 中：需全量回归 |
| 5 | 补 §4 / §5 用例并修复；统一 NUMERIC scale | 低 |
| 6 | 删除重载表、`BOUND_COMPARISON`、`try_cast`、`output_scale` 等 | 低 |
| 7 | 聚合重构 | 中高：涉及 HashAgg 热路径 |
| 8 | 其余清理 | 低 |

每阶段结束跑：`meson test -C build --print-errorlogs`、`pg_yaap_layer_deps`、`pg_regress` 全量与 TPC-H Python 集成测试；阶段 2、3、4 额外对比 TPC-H 计划（EXPLAIN）与结果。

---

## 附：版本变化

### v2 → v3

| v2 | v3 |
|---|---|
| 合成绑定接口"沿 PG 隐式 cast 方向提升类型、插 cast"（如 DATE/TIMESTAMP → TIMESTAMP，DECIMAL/DOUBLE → DOUBLE） | 对齐 PG planner：**优化阶段不做类型提升**，只做"复用已有绑定 / 同比较族内选择 / 失败放弃"；DECIMAL/DOUBLE 合成改为放弃 |
| 无比较族概念 | 新增 §0.4：参照 PG EquivalenceClass + btree opfamily，引入比较族标签，由 adapter 在 Bind 时填充（§7.2） |
| 未审查优化器规则内部 | 新增 §5：谓词传播按名字识别等值、不检查族 / collation、OR 派生用常量类型标注列类型；去相关用 `=` 连接相关副本（NULL 语义）、不检查判等能力、重建等值不复用原绑定 |
| cast 表用途含"optimizer 合成" | cast 表只用于翻译 PG 树中已有的 cast 与 Bind 阶段的等价补 cast |
| §10 类型细节按"排除提升"处理 | 改为由比较族自然隔离（`"char"`、OID、bpchar 长度） |

### v1 → v2

| v1 | v2 |
|---|---|
| 建议把 `ResolveOverload` 升级为唯一的通用重载解析入口 | PG-only：删除通用重载表，语义以 PG analyze 结果为准 |
| optimizer 合成失败的处理未定义 | Bind 失败 → Unsupported；Optimize 失败 → 放弃改写 |
| 讨论是否单独建模物理表示转换 | 不单独建模；`kChar1ByteToStr` 留在 Specialize，以类型元数据触发 |
| 结果类型依赖 `has_const` 列为 P2 | 升为 P0 |
| `EvalBatchArena` 去虚化为可选 | 明确去虚化 |
