# TPC-DS SF1 摸底报告与支持路线图

本文档记录 `pg_yaap` 在 TPC-DS SF1（99 题 / 103 条 SQL 语句，PostgreSQL 18.3）上的首次全量摸底结果，并按根因归类缺失的算子、表达式、优化器/翻译器能力与正确性缺陷，作为打通 SF1（99/99）并向 SF10 / SF100 推进的实施路线图。

---

## 0. 环境与摸底基线

- **数据目录**：`/Users/chenyunwen/proj/postgres/tpcds-sf1`（端口 `55434`，socket `/tmp`，库名 `tpcds`，`shared_buffers=4GB`，预加载 `pg_yaap,pg_duckdb`）
- **数据规模**：25 张 TPC-DS SF1 表（原始 `.dat` 来自 `/Users/chenyunwen/proj/tpcds/data-sf1/`，导入耗时 15.94s，已完成 `VACUUM ANALYZE`；最大表 `inventory` 11.75M 行 / `store_sales` 2.88M 行）
- **查询集**：基于 `/Users/chenyunwen/proj/tpcds/query-templates-local` 使用 `dsqgen -SCALE 1 -QUALIFY Y -DIALECT netezza` 生成 99 题（共 103 条语句，其中 `q14/q23/q24/q39` 各含 2 条语句），并仅做标准 PostgreSQL 方言适配（`± N days` → `± interval 'N days'`、Q30 `c_last_review_date_sk` → `c_last_review_date`、Q36/Q70/Q86 `ORDER BY` 中展开 `lochierarchy`），存放在 `/Users/chenyunwen/proj/tpcds/queries-sf1/pg/`，**原生 PG `EXPLAIN` 99/99 全部通过**。
- **摸底脚本与原始数据**：`/Users/chenyunwen/proj/tpcds/run_tpcds_sf1_sweep.py`、`/Users/chenyunwen/proj/tpcds/results_sf1_baseline.json`（`pg_yaap.parallel_max_workers=12`、`pg_yaap.memory_limit='4GB'`、对照原生 PG `pg_yaap.enabled=off`）。

### 全量 103 语句摸底汇总（0 Crash / 0 YAAP Timeout）

| 分类 | 数量 | 占比 | 语句列表 |
|---|---:|---:|---|
| **`YAAP_EXACT`**（逐行一致） | 18 | 17.5% | `q03, q24a, q24b, q25, q33, q37, q42, q52, q55, q56, q60, q62, q82, q85, q88, q91, q92, q96` |
| **`YAAP_CLOSE`**（数值精度容差内） | 1 | 1.0% | `q26` |
| **`YAAP_OK_PG_TIMEOUT`**（YAAP 跑通，PG >20s 超时待复核） | 5 | 4.9% | `q01 (151ms), q04 (8.6s), q06 (548ms), q11 (3.9s), q95 (1.2s)` |
| **`YAAP_MISMATCH`**（YAAP 跑通但结果与 PG 不一致） | 31 | 30.1% | `q07, q09, q12, q13, q15, q20, q22, q28, q31, q38, q43, q48, q50, q51, q59, q66, q67, q71, q72, q76, q77, q80, q83, q84, q87, q89, q93, q94, q97, q98, q99` |
| **`YAAP_TRANS_ERR`**（优化器生成计划但 translator 下沉失败） | 33 | 32.0% | 见下方细分（12 类根因） |
| **`PG_FALLBACK`**（优化器注册前拒收，安全回退 PG） | 12 | 11.7% | 见下方细分（仅 3 个 PG NodeTag） |
| **`YAAP_OTHER_ERR`**（执行期报错） | 3 | 2.9% | `q14a, q14b, q32` |
| **合计** | **103** | **100%** | **0 Crash，0 YAAP 超时** |

---

## 1. 缺失算子 / SQL 特性与优化器拒收（12 条 `PG_FALLBACK` + 1 条缺失聚合）

### 1.1 `GROUP BY ROLLUP / GROUPING SETS` 与 `GROUPING()` 函数（影响 ~10 题）
- **现状**：
  - `YaapAdapter::TranslateAggregate`（`src/optimizer/adapter/yaap_adapter.cpp:2356`）目前**忽略 `pg_query->groupingSets`**，把 `GROUP BY ROLLUP(...)` 静默按普通 `GROUP BY` 执行，导致 **`q22, q67, q77, q80`** 缺少汇总行或产生 `YAAP_MISMATCH`（另外 `q05, q18` 也包含 `ROLLUP`）。
  - 含 `GROUPING(...)` 的 **`q27, q36, q70, q86`** 在 `YaapAdapter` 因 **`Unsupported expression node type: 10`（`T_GroupingFunc`）** 回退 PG。
- **需要补齐**：
  1. 在 `src/optimizer/` 中解析 `Query::groupingSets`（支持 `ROLLUP` / `CUBE` / `GROUPING SETS`），展开为多组 `grouping_sets` 元数据（或标准 DuckDB 风格的 `LogicalAggregate::grouping_sets` / `GroupingSets` 展开算子）及 `GROUPING(...)` 位掩码列。
  2. 在物理执行层支持多 grouping-set 聚合与 `GROUPING()` 整数输出（也可在优化器层对无 `DISTINCT` 的标准 `ROLLUP` 展开为 `UNION ALL` 或多分组聚合算子）。

### 1.2 `T_ArrayCoerceExpr`（`IN (...)` 类型强转数组，6 条 `PG_FALLBACK`）
- **影响**：`q10, q16, q34, q46, q68, q73`（`Unsupported expression node type: 29`）。
- **根因**：`ScalarArrayOpExpr` 的右操作数为 `ArrayCoerceExpr`（如 `char(n)`/`varchar(n)` 列与字面量数组比较时的元素强转）。
- **修复**：在 `src/optimizer/adapter/yaap_adapter.cpp` 支持解包 `ArrayCoerceExpr`（对元素逐个应用或展开为标量转换/常量列表）。

### 1.3 `T_CaseTestExpr`（简单形式 `CASE expr WHEN val THEN ...`，2 条 `PG_FALLBACK`）
- **影响**：`q39a, q39b`（`Unsupported expression node type: 34`，SQL：`case mean when 0 then null else stdev/mean end`）。
- **修复**：在 `YaapAdapter` 处理 `CaseExpr` 时，若 `case_expr->arg != nullptr`，在翻译 `when->expr` 期间绑定当前 `CaseTestExpr` 为 `case_expr->arg` 的翻译结果（脱糖为 searched `CASE WHEN arg = val ...`）。

### 1.4 缺失聚合函数 `stddev_samp`（1 条 `YAAP_TRANS_ERR` + `q39a/q39b` 后续依赖）
- **影响**：`q17`（`optimizer agg rejected: aggregate classify failed fn=stddev_samp`），以及解锁 `T_CaseTestExpr` 后的 `q39a, q39b`（`q35, q74` 等模板中也可能使用）。
- **修复**：在 `TdcAggKind` / `PhysicalHashAggregate` / `yaap_opt_translator` 中新增 `STDDEV_SAMP`（建议 Welford 或 `(count, sum, sum_sq)` 24B/32B 可并行 combine 累加器，跳过 NULL，样本数 `< 2` 返回 `NULL`）。

---

## 2. 正确性缺陷排查（31 条 `YAAP_MISMATCH` —— 集中于 7 类高频根因）

摸底发现的 31 条结果不一致并非零散个案，而是集中在极少数高杠杆基础语义 bug 上，**修完前 4 项预计可一次修复 20+ 条 mismatch**：

### 2.1 【最高优先级】聚合函数忽略 `NULL` 标志 + 读未初始化槽位导致**非确定性**（估计影响 12+ 题）
- **实锤代码位置**：`src/executor/engine/parallel/pipeline/physical_hash_aggregate.cpp:1799-1863`（以及常规 `HashAgg` / `PerfectHashAgg` / `tuple_data_ops.cpp` 全部聚合更新路径）。
- **现象**：
  - `SUM_INT64` / `SUM_NUMERIC` / `AVG_NUMERIC` / `MIN_*` / `MAX_*` **未检查 `in.nulls[agg.src_col_idx][r] != 0`**！
  - 直接导致：
    1. `AVG(col)` 把 `NULL` 行计入分母 `cnt += 1`（`q07` 实测 `47.595 / 63.46 = 3/4`、`q13` 实测 `33.375 / 35.60 = 15/16`、`q09, q22, q28`）。
    2. `SUM(CASE WHEN cond THEN x ELSE NULL END)` 累加了 `NULL` 槽位残留值（`q43, q59` 数值放大 5x+）。
    3. 读取 `NULL` 行的未初始化/复用 `DataChunk` 槽位导致**同一查询多次执行结果漂移（甚至 `w=1` 也漂移）**：实测 `q48, q50, q71 (w12a=1113 行 vs w12b=0 行), q93, q97` 均存在非确定性！
    4. 全 `NULL` 分组的 `SUM/MIN/MAX/AVG` 需返回 `NULL` 而非 `0`（需跟踪 `non_null_count` 或 `has_value` 标志）。
- **同时排查**：`q71` 在 `w=12` 下偶发 `0` 行，需一并排查并发 `HashJoin` / `UNION ALL` / Runtime Filter 在多线程下是否存在竞态或未初始化状态。

### 2.2 `GROUP BY` 丢弃 `NULL` 分组键 & 无分组 `COUNT(DISTINCT)` 重复输出空行（影响 `q15, q66, q94, q99`）
- **`q66`（5 行变 4 行）、`q99`（90 行变 72 行，恰好少 1/5）**：`warehouse` 第 5 行含 `NULL` 属性，`GROUP BY` 或 `substr(w_warehouse_name, 1, 20)` 丢掉了含 `NULL` 的分组。
- **`q15`**：`ca_zip` 含 `NULL` / 空字符串分组排序与匹配异常。
- **`q94`**：无 `GROUP BY` 的 `COUNT(DISTINCT ws_order_number)` 输出了 **2 行**（多出一条空聚合行 `0 | 0.00 | 0.00` + 正常行 `22 | 28582.64 | -5127.54`）。

### 2.3 `CHAR(n)`（`bpchar`）尾部空格语义不一致（影响 `q84` 及多个字符串比较/拼接/集合操作）
- **`q84`**：`coalesce(c_last_name,'') || ', ' || coalesce(c_first_name,'')`：PG 中 `bpchar` 隐式转 `text` 参与 `||` 会**去掉尾部空格**（`Quinn, Ryan`），而 YAAP 直接拼接了定长填充空格（`Quinn                         , Ryan                `）。
- 需系统核查 `bpchar` 在 `||`、`SUBSTR`、`IN`、`GROUP BY`、`HASH JOIN`、`INTERSECT/EXCEPT`、`ORDER BY` 中的去尾空格与比较语义。

### 2.4 窗口函数 `SUM(SUM(...)) OVER` / `AVG(SUM(...)) OVER` / 帧累计（影响 `q12, q20, q51, q67, q89, q98` + `q47, q57`）
- **`q12, q20, q98`**：`sum(x)*100 / sum(sum(x)) over (partition by i_class)` 中 `revenueratio` 全为 `0.000000`（疑似 `PhysicalWindow` 未正确读取 `wide128` 数值列或 `SUM` 窗口输出类型/scale 错位）。
- **`q89`**：`avg(sum(ss_sales_price)) over (...)` 导致外层过滤返回 0 行。
- **`q51`**：`sum(...) over (partition by ... order by d_date rows between unbounded preceding and current row)` + `FULL OUTER JOIN` 返回 0 行。
- **`q47, q57`**（`YAAP_TRANS_ERR`）：`optimizer window rejected: missing column binding (5,0)`（CTE / 聚合 + 多窗口函数场景下的列绑定丢失）。

### 2.5 集合运算 `INTERSECT` / `EXCEPT` 语义（影响 `q38, q87`）
- **`q38`**（`INTERSECT`）：PG=`104`，YAAP=`0`！
- **`q87`**（`EXCEPT`）：PG=`46753`，YAAP=`45911`。
- 两者均是对 `(c_last_name, c_first_name, d_date)`（含可空 `bpchar` 列）做集合运算，需核查 `PhysicalHashJoin`/去重实现中 `NULL` 相等语义（`INTERSECT/EXCEPT` 中 `NULL = NULL` 为真，区别于普通 `INNER JOIN`！）及 `bpchar` 哈希比较。

### 2.6 整数除法语义（影响 `q83`，并核查相关比率计算）
- **`q83`**：`sr_item_qty / (sr_item_qty + cr_item_qty + wr_item_qty) / 3.0 * 100`：PG 中 `bigint / bigint` 为**截断整除**（`24 / 71 = 0`），而 YAAP 提升为浮点/小数除法（得到 `11.2676`）。同时行数 `pg=4 vs yaap=5` 需一并排查。

### 2.7 `LEFT/FULL OUTER JOIN`、`IS NULL` 过滤、CTE 自连接与过滤条件（影响 `q31, q72, q76, q93, q97`）
- **`q31`**：多路 CTE 自连接返回 0 行（PG 51 行）。
- **`q76`**：`WHERE ss_addr_sk IS NULL` 等 `IS NULL` 条件下计数偏高（PG 7 vs YAAP 19）。
- **`q72, q93, q97`**：`LEFT OUTER JOIN` / `FULL OUTER JOIN` 搭配 `CASE WHEN ... IS NOT NULL`（需在修完 2.1 NULL 聚合/未初始化槽位后复测确认剩余差异）。

---

## 3. Translator 下沉与执行期错误（33 条 `YAAP_TRANS_ERR` + 3 条 `YAAP_OTHER_ERR`）

按收益从高到低归为 10 项：

| # | 根因分类 | 数量 | 涉及语句 | 关键位置与修复方向 |
|---:|---|---:|---|---|
| 1 | `IN (1999, 1999+1, ...)` 未常量折叠（`any/all lowering failed member idx=1`） | **7** | `q23a, q23b, q29, q53, q63, q74, q79` | `yaap_opt_translator_filters.cpp:793` 仅接受 `BoundConstantExpression`；在 `src/optimizer/` 增加常量折叠（`1999+1 -> 2000`、`1212+1 -> 1213`），或在 translator 求值常量表达式 |
| 2 | `CAST(x AS DECIMAL(p,s))` 产生 `numeric(val, typmod)` 2 参数函数，schema 推断失败 | **4** | `q05, q49, q61, q90` | `yaap_opt_translator_exprs.cpp` / `InferProjectionExprSchema` 识别 2 参数 `numeric(x, typmod)` 强转并推导正确 `NUMERIC` scale/typmod |
| 3 | 表达式 / 非等值 Join（`no usable equi-join keys`） | **3** | `q02 (d_week_seq1 = d_week_seq2 - 53)`, `q19 (substr <> substr)`, `q54 (between)` | 在优化器将等值一侧表达式下推为子节点 `Projection`（提取等值键 `d_week_seq2 - 53`），对纯非等值/范围连接支持 `CrossProduct + Filter` 或 `BlockwiseNLJoin` |
| 4 | 聚合参数为 `CAST(... AS DECIMAL)` 或含 `DATE` 比较的 `CASE` | **3** | `q18, q21, q40` | `classify aggregate expr lowering failed`：支持 `numeric(x, typmod)` 及 `CASE WHEN d_date < date '...'` 在聚合输入预投影中下沉 |
| 5 | CTE / 去相关后的 `HashJoin` 输出列映射缺失（`hash join output mapping missing ref`） | **3** | `q30, q65, q81` | 均为 correlated `AVG() * 1.2` 模式，定位优化器/translator 的列绑定丢失（`ref=(8,5)` / `(10,1)`） |
| 6 | MARK Join 布尔列参与 `OR` / 复合 `deferred post-join filter` | **3** | `q35, q45, q69` | `EXISTS (...) OR EXISTS (...)`、`NOT EXISTS AND NOT EXISTS`、`col IN (...) OR col IN (subquery)`：支持 post-join `ApplyProjectionBackedFilters` 处理 mark 布尔列与 `OR` 谓词 |
| 7 | `IS NULL` 扫描过滤 & 复杂 `OR/IN` 扫描合取 | **3** | `q44, q78` (`is_null`), `q08` (`conjunction`) | `yaap_opt_translator_filters.cpp` 补齐 `is_null` 与复杂 `OR`/`IN(substr(...))` 的 `ProjectionBackedFilter` 下沉 |
| 8 | Join 残余比较 & Scan 比较表达式下沉 / 绑定丢失 | **4** | `q41, q58` (join compare), `q64, q75` (scan compare) | `q58`/`q64` 支持比较右侧为算术乘法 `0.9 * rhs` / `2 * sum(...)`；排查 `q41`/`q75` 绑定缺失（`lhs_found=0`） |
| 9 | 窗口函数列绑定丢失 | **2** | `q47, q57` | `optimizer window rejected: missing column binding (5,0)`（多窗口/CTE 聚合列传递） |
| 10 | 执行期报错（Numeric Filter Rescale & 共享 Spill 文件打开失败） | **3** | `q14a` (`failed to open shared spill file`), `q14b, q32` (`hash join numeric filter rescale failed`) | `q14b/q32` 检查 HashJoin 残余比较中高精度 numeric（如 `1.3 * avg(...)`）rescale 溢出/scale 转换；`q14a` 检查多 pipeline 共享 spill 文件路径/生命周期 |

---

## 4. 建议分批落地计划（先 SF1 99/99，再 SF10 / SF100）

### Batch A：基础正确性与高收益“速赢”修复（目标：19/103 → ~60+/103）
1. **修复全部聚合算子的 `NULL` 检查与未初始化槽位**（`SUM/AVG/MIN/MAX` 跳过 `NULL`、全 `NULL` 返回 `NULL`、清理非确定性来源 + 排查 `q71` 并发竞态）。
2. **修复 `GROUP BY` NULL 键丢弃与无分组 `COUNT(DISTINCT)` 双行 bug**（`q15, q66, q94, q99`）。
3. **优化器常量折叠 + `T_ArrayCoerceExpr` + `T_CaseTestExpr`**（一次解锁 `q23a/b, q29, q53, q63, q74, q79` + `q10, q16, q34, q46, q68, q73` + `q39a/b` 共 **15 条**！）。
4. **`numeric(x, typmod)` 强转、`is_null` 扫描过滤、`stddev_samp` 聚合**（解锁 `q05, q17, q18, q21, q40, q44, q49, q61, q78, q90`）。

### Batch B：窗口函数、`bpchar`、`INTERSECT/EXCEPT` 与整除语义（目标：~60 → ~82/103）
1. 修复 **`PhysicalWindow`** 对 `wide128` 聚合输出（`SUM(SUM)` / `AVG(SUM)`）及窗口帧（`ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`）与列绑定（`q12, q20, q47, q51, q57, q67, q89, q98`）。
2. 统一 **`bpchar` (`CHAR(n)`)** 去尾空格与比较语义（`q84` 等）及 **整数截断除法**（`q83`）。
3. 修复 **`INTERSECT` / `EXCEPT`** 对 `NULL` 与 `bpchar` 的语义（`q38, q87`）。

### Batch C：`GROUP BY ROLLUP / GROUPING()`、复杂 Join 与残余过滤收口（目标：~82 → 103/103）
1. 完整支持 **`GROUP BY ROLLUP` / `GROUPING SETS` / `GROUPING()`**（`q05, q18, q22, q27, q36, q67, q70, q77, q80, q86`）。
2. 支持 **MARK Join 复合 `OR`/`AND` 过滤**（`q35, q45, q69`）、**表达式等值键提取与非等值 Join**（`q02, q19, q54`）、**`q30/q65/q81/q41/q58/q64/q75` 绑定与比较下沉**。
3. 修复执行期 **`hash join numeric filter rescale failed`**（`q14b, q32`）与 **`failed to open shared spill file`**（`q14a`）。
4. 对全部 99 题（103 语句）与原生 PG / `pg_duckdb` 逐行验收 100% 通过后，再启动 **SF10** 扩展与内存/Spill 压测，最后冲刺 **SF100**。
