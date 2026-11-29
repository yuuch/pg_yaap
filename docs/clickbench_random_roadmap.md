# ClickBench `random/` 支持路线图（第一批 & 第二批）

本文档梳理 `pg_yaap` 要正面通过 ClickBench 随机基准（`ClickBench/random/`，不依赖运行时报错回退 PostgreSQL）所需补齐的算子、表达式、优化器合法化与执行层能力，分为**第一批**和**第二批**落地清单。

---

## 0. 背景与当前基线

### ClickBench `random/` 考核范围
ClickBench `random/`（参见 `ClickBench/random/README.md` 与 `generate-queries.py`）每轮用随机种子通过 `clickhouse-obfuscator` 重新合成数据，并用 LLM 生成 100 条仅针对 `hits` 表的可移植标准 SQL（确定性 `ORDER BY`、输出 1–100 行、禁止对大整数列做 `SUM/AVG`），固定覆盖以下 17 类特性：
- 自连接（`INNER / LEFT / RIGHT / FULL OUTER JOIN`）
- `CTE (WITH)`（含多级、相互引用与复用）
- 派生表、多层嵌套聚合、`GROUP BY ... HAVING`
- `IN / NOT IN`、`EXISTS / NOT EXISTS`、标量子查询、相关子查询
- 窗口函数（`ROW_NUMBER / RANK / DENSE_RANK / LAG / LEAD`、窗口 `SUM/COUNT`、帧与组内 Top-N）
- 集合运算（`UNION / UNION ALL / INTERSECT / EXCEPT`）
- `COUNT(DISTINCT ...)`（含单查询多个 `COUNT(DISTINCT)`）
- `CASE` 条件表达式与条件聚合（`SUM(CASE WHEN ...)`）
- 字符串与时间函数（`CHAR_LENGTH / LOWER / UPPER / SUBSTRING(s,start,len) / TRIM / || / LIKE / EXTRACT / DATE_TRUNC / INTERVAL / CAST(... AS DOUBLE PRECISION) / ROUND / FLOOR / ABS / COALESCE / NULLIF`）

### 当前摸底基线（基于 `ClickBench/random/results/20261118/aac95542-7676-4b34-b581-a4b66ed92b1e.json` 共 100 条查询）
在 10 万行抽样库上对比原生 PG（`pg_yaap.enabled = off`）的全量摸底结果：
- **11 / 100**：YAAP 完整执行，结果与原生 PostgreSQL **逐行一致**（`q008, q013, q026, q031, q036, q048, q065, q068, q074, q093, q094`）。
- **45 / 100**：在 `pg_yaap_try_build_optimizer_plan`（`src/bridge/optimizer_registry.cpp:46-94`）中被 `"Unsupported ..."` 异常在注册前拒收，安全交由原生 PG 执行（主要是多窗口、部分 CTE/子查询/外连接/表达式节点组合）。
- **15 / 100**：在 YAAP 优化器阶段直接 `ereport(ERROR)`：
  - 11 条：`Only UNION ALL set operations are supported`（`q006, q025, q029, q039, q044, q052, q057, q063, q073, q084, q099`）
  - 4 条：`Uncanonicalized aggregate expression remains in PhysicalProjection.select_list`（`q004, q051, q056, q067`）
- **29 / 100**：已生成并注册 YAAP 物理计划，但在 `ExecutorStart`（`yaap_opt_translator`）阶段报错：
  - 8 条：`node type has no executor adapter yet`（`WINDOW` 7 条含 `q010, q014, q016, q020, q027, q066, q072`、`SET_OPERATION` 1 条 `q014`、`DISTINCT` 1 条 `q050`）
  - 21 条：`optimizer physical plan could not be lowered; inspect optimizer-provided bindings and output dictionaries`

---

## 一、第一批：高频表达式、聚合绑定与优化器合法化修复（已完成 ✅）

**目标**：在不引入大新物理算子的前提下，先消灭现有 `TableScan / Filter / Projection / HashAgg / HashJoin / OrderBy / TopN` 路径下的 **21 条 translator 下沉失败 + 4 条优化器合法化错误**，将 YAAP 独立跑通率从 `11/100` 拉升至 `~35+/100`。

**落地验证结果（10 万行 `test_cb_rand` 对照原生 PG `pg_yaap.enabled=off`）**：
- YAAP 独立跑通并逐行一致（含数值精度容差 `< 1e-10`）：**`11/100 -> 35/100`**（28 条完全一致 + 7 条数值精度 `< 1e-10`，**0 mismatch**）。
- 本批目标 25 条中全部 **24 条非窗口查询全部通过**（`q004, q018, q022, q028, q032, q037, q041, q042, q045, q056, q060, q062, q064, q067, q071, q076, q080, q082, q085, q089, q091, q096, q097, q100`）；`q051` 的优化器 `Uncanonicalized aggregate` 已修复并推进至第二批 `WINDOW` 节点。
- 100 题中 **translator lowering 失败清零（21 -> 0）**，`meson test` 4/4 通过，标准 ClickBench 43 条零回归。

### 1.1 `CASE WHEN` 投影与条件聚合 `SUM(CASE WHEN ...)` / `COUNT(...)`
- **现状与样例**：
  - 100 题中有 **39 条**使用 `CASE`，本批实测直接导致 **8 条**下沉失败。
  - 投影报错（4 条，如 `q032`, `q037`, `q045`）：`optimizer projection rejected: expr lowering failed fn=case`（条件中嵌套 `LIKE`、字符串比较、mark 列、或分支返回字符串常量/混合类型）。
  - 聚合报错（4 条，如 `q022`, `q071`, `q060`）：`classify aggregate expr lowering failed fn=sum arg_type=4`、`aggregate classify failed fn=count`。
- **关键位置**：
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_exprs.cpp`（`VecExprProgram` 中 `CASE` / `LIKE` / 字符串分支构造，及行 1437 附近的聚合参数分类与预计算下沉）
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_scan_agg.cpp`（行 290–333 投影下沉）
- **需要做什么**：
  1. 打通 `CASE WHEN <cond> THEN <val> ELSE <val> END` 在 `VecExprProgram` 中的向量化求值：支持条件里含 `LIKE` / `CHAR_LENGTH` / 比较 / `mark` 布尔列，并支持分支结果为字符串常量（如 `'https' / 'http' / 'other'`）及整型/浮点型。
  2. 支持聚合函数入参为任意可向量化表达式（如 `SUM(CASE WHEN URL LIKE '%.html%' THEN 1 ELSE 0 END)`、`COUNT(CASE ...)`），在 `HashAgg` 输入投影阶段统一物化为临时列或直接通过表达式分类器下沉，避免 `classify aggregate expr lowering failed`。

### 1.2 非纯列 `GROUP BY` 表达式与分组列绑定丢失修复
- **现状与样例**：
  - 非列分组键（3 条，如 `q042`：`GROUP BY EXTRACT(HOUR FROM EventTime)`）：`optimizer agg rejected: non-column group expr lowering failed type=4`。
  - 分组列绑定丢失（4 条，`q062, q080, q085, q100`）：`optimizer agg rejected: missing translated group column binding=(0,9) child_cols=...`（常出现在多层聚合、CTE、或 `EXISTS`/`IN` 半连接之上）。
- **关键位置**：
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_scan_agg.cpp`（行 756、774、809、826）
  - `src/optimizer/optimizer/remove_unused_columns.cpp` 与 `src/optimizer/physical/physical_plan_generator.cpp`（检查是否在上游裁剪或投影重绑定中丢失了列映射）
- **需要做什么**：
  1. 修复 `HashAgg` 对非列分组表达式（`EXTRACT(...)`、`CASE ...`、`FLOOR(...)`、`LOWER(SUBSTRING(...))` 等）的下沉路径：保证其能在 `HashAgg` 输入前正确计算或经由优化器下推到子节点 `PhysicalProjection`（按 `AGENTS.md` #2 优先在 `src/optimizer/` 规范化分组表达式，避免在 translator 中打补丁）。
  2. 排查 `q062, q080, q085, q100` 的列绑定链：定位 `missing translated group column` 究竟是优化器 `RemoveUnusedColumns`/CTE 输出映射漏列，还是 `HashAgg`/`HashJoin` 输出列字典重排时未保留原 `(table_index, column_index)` 绑定。

### 1.3 便携 SQL 高频内置标量函数下沉补齐
- **现状与样例**：
  - `ROUND(x, n)`（100 题中出现 12 次，如 `q091`）：`optimizer projection rejected: expr lowering failed fn=round`。
  - `DATE_TRUNC('unit', t)` 参与过滤/比较（`q028`：`WHERE DATE_TRUNC('hour', t_first) = DATE_TRUNC('hour', t_last)`）：`prefix compare rejected IsPrefixSliceExpr fn=date_trunc`。
  - `TRIM` / `btrim` 参与扫描过滤（`q064`）：`scan compare lowering failed fn=<> lhs_fn=btrim`。
- **关键位置**：
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_exprs.cpp`
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_filters.cpp`（行 168、471、558）
  - `src/executor/engine/`（`VecExprProgram` 标量算子集）
- **需要做什么**：
  1. 补齐并统一验证 ClickBench `random/` 规范中明确列出的全部标量函数（既支持出现在 `SELECT`/`GROUP BY`，也支持出现在 `WHERE`/`HAVING` 比较表达式两侧）：
     - 数值：`ROUND(x, n)` / `ROUND(x)`、`FLOOR`、`ABS`、`CAST(... AS DOUBLE PRECISION)`、`COALESCE`、`NULLIF`
     - 字符串：`CHAR_LENGTH`（24 次）、`LOWER`、`UPPER`、`SUBSTRING(s, start, len)`、`TRIM` / `btrim`、`||` 字符串拼接、`LIKE` / `NOT LIKE`
     - 时间：`EXTRACT(field FROM ts/date)`、`DATE_TRUNC('unit', ts)`、日期/时间间隔比较
  2. 解除 `yaap_opt_translator_filters.cpp` 中对 `date_trunc`、`btrim` 等函数在比较谓词中的过度收窄（不要把普通函数比较误走 `IsPrefixSliceExpr` 失败直接拒收，应回落到通用 `VecExprProgram` 过滤求值）。

### 1.4 单查询多 `COUNT(DISTINCT ...)` 聚合
- **现状与样例**：
  - 100 题中有 **51 条**含 `COUNT(DISTINCT)`，部分查询同时对多个不同列做去重计数（如 `q096` 同时含 `COUNT(DISTINCT UTMTerm)` 和 `COUNT(DISTINCT UserID)`）。
  - 当前在 `yaap_opt_translator_nodes_scan_agg.cpp:717` 报错：`multiple COUNT(DISTINCT) aggregates not yet supported`。
- **关键位置**：
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_scan_agg.cpp`（行 717）
  - `src/executor/engine/parallel/pipeline/physical_hash_aggregate.hpp` / `.cpp`
- **需要做什么**：
  1. 将 `HashAggSharedPayload` / `PhysicalHashAggregate` 中单一 `distinct_partitions` 槽位扩展为按 DISTINCT 聚集下标数组管理的多个去重分区状态（或复用优化器拆分为多路去重/复合键方案），并沿用本轮已验证的分片与 spill 淘汰机制防止高基数 OOM。

### 1.5 `HASH_JOIN` 残余谓词（Residual Filter）复合表达式下沉
- **现状与样例**：
  - `q018`（`HAVING CAST(COUNT(*) AS DOUBLE PRECISION) / COUNT(DISTINCT UserID) >= (SELECT AVG(r) ...)`）在零键标量残余连接中报：`join compare lowering failed fn=>= lhs_type=4 lhs_fn=/ rhs_binding=(9,0)`。
- **关键位置**：
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_filters.cpp`（行 1037）
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_join.cpp`（行 430–600）
- **需要做什么**：
  1. 允许 Join 残余谓词两侧包含通用算术/类型转换表达式（如 `CAST(...) / col >= rhs_col`），统一通过 Join 合并后的左右列字典构造 `VecExprProgram` 求值，而非只支持裸列对裸列比较。

### 1.6 优化器未规范化聚合表达式修复（4 条规划期报错）
- **现状与样例**：
  - `q004, q051, q056, q067` 在 `PhysicalPlanGenerator` 报错：`Uncanonicalized aggregate expression remains in PhysicalProjection.select_list`（`src/optimizer/physical/physical_plan_generator.cpp:559`）。
  - 触发场景：
    - `q056`：`ORDER BY MIN(CHAR_LENGTH(Title))`（`ORDER BY` 里带未出现在 `SELECT` 列表中的聚合函数）
    - `q004, q051, q067`：`WHERE col = (SELECT ... ORDER BY COUNT(*) DESC LIMIT 1)` / `IN (SELECT ... ORDER BY COUNT(*) DESC LIMIT 1)` 子查询中同时含 `ORDER BY <agg>` 与 `LIMIT`。
- **关键位置**：
  - `src/optimizer/adapter/yaap_adapter.cpp`
  - `src/optimizer/physical/physical_plan_generator.cpp`（行 559）
  - `src/optimizer/planner/`（子查询去相关与聚合输出列规范化）
- **需要做什么**：
  1. 检查 `YaapAdapter` 处理 `ORDER BY <agg>`（含子查询内 `ORDER BY COUNT(*) DESC LIMIT 1`）时，是否将排序用聚合正确登记进 `LogicalAggregate::expressions` 并在上层 `Projection` / `OrderBy` 中改写为指向该聚合输出的 `BoundColumnRefExpression`，消除残留的 `BoundAggregateExpression`。

### 第一批验收标准
- `meson test` 单元与自测全部通过。
- 在 10 万行 `hits` 抽样库上，上述 **21 条 translator 下沉失败（不含缺算子的 8 条）+ 4 条优化器报错**全部转为 YAAP 正常执行，且输出与原生 PostgreSQL（`pg_yaap.enabled = off`）逐行一致。
- 新增针对 `CASE`、`SUM(CASE)`、`ROUND`、`DATE_TRUNC`、`TRIM`、非列 `GROUP BY`、多 `COUNT(DISTINCT)`、`ORDER BY <agg>` 子查询的 `pg_regress` / 单元测试用例。

---

## 二、第二批：缺失物理执行算子与复杂 SQL 形态补齐（已完成 ✅）

**目标**：补齐 `random/` 中最核心的缺失物理算子（`WINDOW`、集合运算、`DISTINCT`）以及此前仍被 `YaapAdapter` 拒收走回 PG 的复杂形态（多 CTE 作用域、多窗口、`RIGHT/FULL OUTER JOIN`、相关子查询变体、无 `FROM` 标量子查询），使 100 条随机查询由 YAAP 自身端到端执行。

**落地验证结果（10 万行 `test_cb_rand` 对照原生 PG `pg_yaap.enabled=off`）**：
- YAAP 端到端独立跑通并逐行一致：**`35/100 -> 100/100`**（89 条完全一致 + 11 条浮点精度容差内一致，**`0` mismatch、`0` 执行期报错、`0` 规划期报错、`0` 回退 PG**）。
- 本批新增与修复核心能力：
  - **并行窗口算子 `PhysicalWindow`**（`physical_window.{hpp,cpp}`）：哈希分区 + 分区内多键排序 + `ROW_NUMBER / RANK / DENSE_RANK / LAG / LEAD / SUM / COUNT / AVG / MIN / MAX`、多窗口规格串联（按 `winref` 拆分）、嵌套 `WindowFunc` 发现、以及 `ROWS/RANGE` 滑动帧（含 `OFFSET PRECEDING/FOLLOWING` 常量解包与 scaled-numeric `AVG`）。
  - **完整集合运算与去重**：`UNION ALL`（扩展 `PhysicalMaterialize` 多分支并行汇聚 + 嵌套多路 `UNION ALL` 绑定重写）、`UNION`（`DISTINCT` + `UNION ALL`）、`INTERSECT`（`DISTINCT` + `SEMI JOIN`）、`EXCEPT`（`DISTINCT` + `ANTI JOIN`），以及 `PhysicalDistinct` 复接零聚集 `PhysicalHashAggregate`。
  - **外连接、CTE 与子查询语义修复**：
    - `YaapAdapter` 栈式 `cte_scopes_`（正确处理 `ctelevelsup` 与多层 CTE 嵌套/复用，递归 CTE 注册前拒收）与 `CoalesceExpr` 翻译。
    - `FULL OUTER JOIN`（`HashJoinMatchMode::FULL` 完整接入混合哈希连接与未匹配 probe/build 双侧补 NULL）。
    - 相关标量 `COUNT` 子查询（`DecorrelateScalarAggregateJoin` 对原无分组 `COUNT` 补 `COALESCE(..., 0)` + 纯相关 `JOIN_SINGLE` 左外语义 + 非相关标量子查询保留 `dependent=false`）及无 `FROM` 顶层标量子查询（保留 `SELECT 1` 等纯常量查询走 PG）。
    - 无分组聚合 0 行输入按 SQL 标准输出 1 行（`COUNT=0`、`SUM/AVG/MIN/MAX=NULL`）；支持零键残余 `SEMI`/`ANTI` 连接、`INT32_DATE`/`INT32_INT4` 与 `INT64_INT8` 连接键自动升宽、`DATE_TRUNC('week', ...)`、`%` 取模、`CAST(int AS VARCHAR)` + `||`、`COUNT(DISTINCT CASE ...)`、以及 `RewriteToProducedBinding` 顶层优先匹配 `GROUP BY` 表达式。
- **回归验证**：
  - `meson test -C build-release --print-errorlogs`：**4/4** 全过。
  - 专项回归 `tests/batch2_window_setop_join.py`：**11/11** 全过（与原生 PG 逐行一致）。
  - 标准 ClickBench 43 条在 `test_cb_rand` 上：**43/43** 全部由 YAAP 接管执行（`0` fallback、`0` error）。
  - TPC-H SF10（`tpch`，12 workers / `shared_buffers=10GB` / `memory_limit=8GB`）：**22/22 EXACT**，2 轮取优总耗时 `20,882.72 ms`（`2026-11-26` 基线 `29,045.89 ms`），无回归。
  - TPC-H SF100（`tpch100g`，12 workers / `shared_buffers=10GB` / `memory_limit=8GB`）：**22/22 PASS**，总耗时 `428,066.97 ms` vs `2026-11-26` 基线 `428,970.12 ms`（`-0.2%`），21/22 逐字节一致且 Q01 `sum_charge` 128 位溢出已修复。

### 2.1 `PhysicalWindow` 并行窗口执行算子（最高优先级，命中 33 / 100 题）
- **现状与样例**：
  - 100 题中 **33 条**含窗口函数（`ROW_NUMBER` 22 条、`LAG` 3 条、`RANK` 2 条、`LEAD` 1 条、窗口聚合/帧若干），其中 7 条已生成 `WINDOW` 物理节点但在 `yaap_opt_translator_support.cpp:280` 报错（`q010, q014, q016, q020, q027, q066, q072`），另有多窗口或带参窗口（`LAG/LEAD/SUM OVER`）在 `yaap_adapter.cpp:2037, 2216, 2225` 被拒收。
- **关键位置**：
  - 优化器接入：`src/optimizer/adapter/yaap_adapter.cpp`（行 2037–2040, 2203–2270）、`src/optimizer/physical/physical_plan_generator.cpp`（行 878）
  - 翻译器与算子：`src/executor/engine/parallel/pipeline/yaap_opt_translator_support.cpp`（行 255）、新增 `physical_window.{hpp,cpp}` 及 `yaap_opt_translator` 节点适配
- **需要做什么**：
  1. **执行算子实现（`PhysicalWindow`）**：
     - 采用“按 `PARTITION BY` 哈希分区（无 `PARTITION BY` 则单分区）-> 分区内按 `ORDER BY` 排序 -> 顺序评估窗口函数”的管线架构（可复用现有 `TupleDataCollection` / `YaapSharedSegmentArena` 分区与排序/溢写基础组件）。
     - 首批覆盖函数：`ROW_NUMBER()`、`RANK()`、`DENSE_RANK()`、`LAG(expr [, offset [, default]])`、`LEAD(expr [, offset [, default]])`、以及 `SUM / COUNT / AVG / MIN / MAX OVER (PARTITION BY ... ORDER BY ... [ROWS/RANGE frame])`。
  2. **优化器增强**：
     - 解除 `yaap_adapter.cpp` 中“仅支持无参窗口函数”和“不支持多窗口规格（`Multiple window specifications`）”的限制：多个不同 `PARTITION BY / ORDER BY` 规格拆分为串联的多个 `LogicalWindow` 节点。
     - 对高频的 `WHERE rn <= K`（`Top-N per group`，17 条）可在后续阶段叠加分区内堆裁剪优化，避免全分区排序。

### 2.2 完整集合运算：`UNION ALL` / `UNION` / `INTERSECT` / `EXCEPT`（命中 15 / 100 题）
- **现状与样例**：
  - 100 题中有 **15 条**集合运算（`EXCEPT` 8 条、`INTERSECT` 6 条、`UNION` 1 条、`UNION ALL` 1 条）。
  - 当前 `yaap_adapter.cpp:1703` 直接抛出 `Only UNION ALL set operations are supported`（导致 11 条在规划期直接报错，见 `q006, q025, q029, ...`）；而 `UNION ALL` 自身（`q014`）虽然生成了 `SET_OPERATION [op=UNION, all=true]`，但在 `yaap_opt_translator_support.cpp` 没有执行适配器。
- **关键位置**：
  - `src/optimizer/adapter/yaap_adapter.cpp`（行 1689–1720）
  - `src/optimizer/physical/physical_plan_generator.cpp`（行 843）
  - `src/executor/engine/parallel/pipeline/`（新增 `PhysicalUnion` / `SetOperation` 执行适配）
- **需要做什么**：
  1. **支持 `UNION ALL` 物理执行**：在 `yaap_opt_translator` 与 Pipeline DAG 中支持多输入串联/并行汇入同一输出（`PhysicalUnion` / 多 Producer Pipeline 汇入同一 `Sink`）。
  2. **在优化器层将去重集合运算规范化为已有算子组合（对齐 DuckDB 思路）**：
     - `A UNION B` -> `DISTINCT(A UNION ALL B)`
     - `A INTERSECT B` -> `DISTINCT(A SEMI JOIN B)`（注意 `IS NOT DISTINCT FROM` 对 `NULL` 的等值语义）
     - `A EXCEPT B` -> `DISTINCT(A ANTI JOIN B)`（同样注意 `NULL` 语义）
     - 若需保留 `INTERSECT ALL / EXCEPT ALL`，可按计数标记或后续按需扩展；ClickBench `random/` 默认标准语义为去重 `UNION / INTERSECT / EXCEPT`。
  3. 同步确保若某类集合运算暂未支持时，抛出的异常前缀符合 `optimizer_registry.cpp` 预注册拒收协议（`"Unsupported query shape: ..."`），不破坏 `AGENTS.md` #1。

### 2.3 `PhysicalDistinct` 物理节点适配器
- **现状与样例**：
  - `q050` 等查询在优化器中产出 `DISTINCT [keys=2]` 节点（`LogicalDistinct -> PhysicalDistinct`），但 `yaap_opt_translator_support.cpp` 未接入，直接报 `node type has no executor adapter yet`。
- **关键位置**：
  - `src/optimizer/physical/physical_plan_generator.cpp`（行 831）
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_support.cpp`（行 255）
  - `src/executor/engine/parallel/pipeline/yaap_opt_translator_nodes_scan_agg.cpp`
- **需要做什么**：
  1. 将 `PhysicalDistinct` 直接下沉复用无聚集函数的 `PhysicalHashAggregate`（`groups = distinct_keys`, `aggregates = []`），或者在 `PhysicalPlanGenerator` 直接把 `LogicalDistinct` 生成为无聚集 `PhysicalHashAggregate`（最简洁且自动继承分区并发、spill 与 100M 内存保护）。

### 2.4 梳理并补齐当前 45 条“规划前回退 PG”的主要形态
- **现状与样例**：
  - 45 条回退查询（如 `q001, q002, q003, q005, q007, q009, q011, q012, q015, ...`）集中在以下几类被 `YaapAdapter` 拒绝的形态：
    1. **多 `CTE (WITH)` 嵌套、相互引用与多处复用**（53 条含 `WITH`，含 CTE 内再带窗口/子查询/聚合，如 `q001, q002, q003`）：需要验证 `YaapAdapter` 的 CTE 作用域解析、列别名绑定，以及 `PhysicalMaterializedCTE` / `PhysicalCTEScan` 在 `yaap_opt_translator` 中的多消费者物化复用。
    2. **`RIGHT JOIN` / `FULL OUTER JOIN`**（如 `FULL` 出现 2 次、`LEFT JOIN` 2 次）：确认 `YaapAdapter` Join 类型映射（行 254）与 `PhysicalHashJoin` 对 `RIGHT` / `FULL` 输出未匹配 build 行路径的端到端支持。
    3. **特殊表达式/子查询形态**：如无 `FROM` 仅由多个标量子查询组成的顶层 `SELECT`（`q015`：`SELECT (SELECT ...) AS a, (SELECT ...) AS b`）、`NOT IN` 与 `NULL` 语义、`ALL/ANY` 标量子查询等。
- **需要做什么**：
  1. 给 `pg_yaap_try_build_optimizer_plan`（在 `pg_yaap_trace_hooks = on` 时）补充一行拒绝原因日志，快速拉出 45 条回退的精确按因统计。
  2. 结合 2.1（Window）、2.2（SetOp）、2.3（Distinct）完成后重跑 100 题统计，逐类消除剩余高频回退原因（尤其是多 CTE 作用域、`RIGHT/FULL JOIN`、无 `FROM` 标量子查询）。

### 第二批验收标准
- 10 万行 `hits` 抽样库上，100 条 `random/` 查询中 **YAAP 接管并正确执行的比例显著提升（目标 ≥ 85–95/100）**，且 **`0` 条在注册后发生 translator/optimizer 错误**，所有 YAAP 执行结果与原生 PG 逐行一致。
- 新增 `WINDOW`（`ROW_NUMBER/RANK/DENSE_RANK/LAG/LEAD/SUM OVER`）、`UNION/UNION ALL/INTERSECT/EXCEPT`、`DISTINCT`、多 `CTE` 与 `FULL/RIGHT JOIN` 的专项单元与 `pg_regress` 回归测试。

---

## 三、后续阶段备忘（大规模 100M / 1B 运行时内存加固）

在第一批、第二批打通功能与语义之后，面向 `c6a.xlarge`（8 GB RAM、`pg_yaap.memory_limit = '1000MB'`）甚至官方 `random/` 的 **10 亿行** + **4 并发**压测，还需做一轮运行时内存加固（已有实测信号）：
- **自连接 / `DelimJoin` DSA OOM**：当前已能跑通的 `q008`（`LEFT_DELIM_JOIN(ANTI)` + `HASH_JOIN`）与 `q036`（`LEFT_DELIM_JOIN` + `HASH_JOIN`）在 100M 表 + `1000MB` 限制下分别在 44 MB / 268 MB DSA 请求处 OOM。需参考本轮 `HashAgg`（提交 `b6b5074`）的治理经验，核查 `PhysicalHashJoin` / `DelimJoin` / `MaterializedCTE` 的分区数、构建侧及时 spill 与消费后 `discard_payload = true` 回收。
- **多查询并发总内存控制**：`ClickBench` 10 并发 QPS 测试与 `random/` 4 并发测试下，`memory_limit` 目前为单查询上限而非实例全局上限，后续需评估是否增加跨查询内存预算协调或并行度自适应。
