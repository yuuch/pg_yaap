# 兼容性与限制

> 返回 [README](../README.zh.md)

pg_yaap 仍处于实验阶段，以单一源码树兼容 **PostgreSQL 15–19**，专注原生 PostgreSQL 堆表上的分析型 `SELECT` 查询，不替代 PostgreSQL 的存储、事务或安全机制。CI 与 Linux 预编译包覆盖 PostgreSQL 15–19（`x86_64` / `aarch64`，主 CI 与默认 Docker 镜像为 PostgreSQL 19），已有基准测试记录亦包含 PostgreSQL 18.3 和 18.7；尚未覆盖全部小版本。

## 支持范围

| 领域 | 支持能力 |
|---|---|
| **查询与规划** | `SELECT`（含无 `FROM` 的 `SELECT` 与 `VALUES`）、非 `security_barrier` 视图、预编译语句（`$1` custom 与 generic 计划）、`EXPLAIN` 与 `EXPLAIN ANALYZE`（含逐算子行数、调用次数与耗时统计） |
| **Join 与子查询** | `INNER`、`LEFT`、`RIGHT`、`FULL OUTER`、`CROSS`、`SEMI`、`ANTI`、`MARK` 与 `SINGLE` Join（含运行时基数校验），以及不等值范围连接（Range Join）；`LATERAL` 子查询；相关及多层嵌套子查询（`EXISTS`、`IN`、`ANY`/`ALL`、标量子查询、`ARRAY(SELECT ...)`） |
| **CTE 与集合操作** | 非递归 `WITH` CTE（支持 CTE 复用）、`WITH RECURSIVE`（`UNION` 与 `UNION ALL`）、`UNION`、`INTERSECT`、`EXCEPT`（`DISTINCT` 与 `ALL`） |
| **聚合与分组** | `GROUP BY`、`ROLLUP`、`CUBE`、`GROUPING SETS`、`GROUP BY DISTINCT`、裸 `HAVING`、聚合 `FILTER (WHERE ...)`、通用及多列 `DISTINCT` 聚合、`SUM`/`COUNT`/`AVG`/`MIN`/`MAX`/`BOOL_*`/`BIT_*`/`STDDEV_*`/`VAR_*`/`STRING_AGG`/`ARRAY_AGG`，以及有序集聚合（`PERCENTILE_CONT`、`PERCENTILE_DISC`、`MODE`） |
| **窗口函数** | `ROW_NUMBER`、`RANK`、`DENSE_RANK`、`LAG`/`LEAD`、`FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`、`NTILE`、`PERCENT_RANK`、`CUME_DIST` 及聚合窗口函数；`ROWS`、`RANGE`（含偏移与前向帧）与 `GROUPS` 帧；`EXCLUDE` 模式；窗口 `FILTER (WHERE ...)` |
| **子句与表达式** | `DISTINCT`、`DISTINCT ON`、`ORDER BY`、`LIMIT`（含 `0`、`NULL`/`ALL`）、`OFFSET`、`FETCH FIRST ... WITH TIES`、`TABLESAMPLE SYSTEM \| BERNOULLI`（含常量 `REPEATABLE`）、`GREATEST`/`LEAST`、`SQLValueFunction`（如 `CURRENT_DATE`、`CURRENT_TIMESTAMP`）、`RowExpr`/`RowCompareExpr`、动态 `ArrayExpr` 与 `= ANY(array)` |
| **表与存储** | PostgreSQL 原生堆表（顺序扫描、B-tree 索引扫描与位图堆扫描）、已填充的物化视图、声明式分区表与继承表（支持静态与动态分区裁剪及多分区并行扫描）、PostgreSQL 18+ `VIRTUAL` 与 `STORED` 生成列、会话 `TEMP TABLE` |
| **数据类型与排序规则** | `bool`、`int2`/`int4`/`int8`/`oid`、`float4`/`float8`、`numeric`（`precision <= 38, 0 <= scale <= 18` 走定点 `DECIMAL`，`strict` 模式下任意精度走 `VARNUMERIC`，均支持 `NaN` 与 `±Infinity`）、`text`/`varchar`/`char(n)`（支持 `bpchar` 尾部空格语义及确定性排序规则下的 `MIN`/`MAX`/`ORDER BY`）、`date`/`time`/`timetz`/`timestamp`/`timestamptz`/`interval`、`uuid`、`bytea`、枚举类型及一维数组 |

## 数值与执行说明

- **`NUMERIC` 执行路径与 `pg_yaap.numeric_mode`：** 声明为 `precision <= 38` 且 `0 <= scale <= 18` 的 `NUMERIC(p, s)`（含 `NaN`、`Infinity` 和 `-Infinity`）走定点 `DECIMAL` 快路径：`precision <= 18` 在热路径使用定标 `int64` 存储（支持内置 LLVM deform JIT，算术溢出时自动提升至 128 位），`SUM`/`AVG` 使用 128 位累加器，19–38 位宽小数使用 128 位存储（仅解释解码，不走 LLVM deform JIT）。默认 `pg_yaap.numeric_mode = 'strict'` 下，无约束 `NUMERIC`、超出 `(p <= 38, 0 <= s <= 18)` 的 `NUMERIC(p, s)`、`BIGINT` 的 `STDDEV_*`/`VAR_*`，以及无法在 128 位定点内证明精确无损的算术/除法，会在 YAAP 内自动绑定或提升为 `VARNUMERIC`（基于 PostgreSQL base-10000 变长载荷，原生支持比较、排序、哈希、分组与 Join，算术和聚合保持任意精度精确结果，但不享受定点数向量化与 deform JIT）。显式设为 `'bounded'` 后，无约束 `NUMERIC` 会按定点 `DECIMAL(18, 3)` 执行并允许有界舍入（`'bounded'` 模式下显式超出 `p <= 38, 0 <= s <= 18` 的 `NUMERIC(p, s)` 及无约束 generic 预编译参数仍走原生 PostgreSQL）。
- **并行与串行阶段：** 会话 `TEMP TABLE` 自动退化为 leader 单进程执行（PostgreSQL 并行 worker 无法访问会话级临时表缓冲区）。`ORDER BY` 的本地有序 Run 构建和 K-way Merge Path 归并均为并行，仅最终有序输出保持单流；无 `PARTITION BY` 但带 `ORDER BY` 的窗口会下推为并行排序后的流式窗口，两者都无的窗口则在单分区上串行执行。
- **Join 枚举、游标与内存预算边界：** 基于代价的 Join 重排在关系数 `<= 24` 且连通子图对预算 `<= 10,000` 内使用精确 `DPhyp`，超出后切到贪心枚举。前向游标（`DECLARE ... CURSOR` / `FETCH n`）会在首次拉取时把完整结果物化到 `Tuplestore`（超出 `work_mem` 后落盘），不支持按批流式输出。`pg_yaap.memory_limit` 和 `pg_yaap.global_memory_limit` 仅统计共享算子载荷；进程私有 `MemoryContext` 与内置 LLVM JIT 状态（另有 8 MiB 共享 `.o` 缓存环与 64 项 L1 缓存上限）不在该预算内。
- **`WITH RECURSIVE` 边界：** 支持 `UNION` 与 `UNION ALL` 递归 CTE；带 `SEARCH`/`CYCLE` 子句或引用外层 `LATERAL` 列的相关递归 CTE 仍走原生 PostgreSQL。
- **覆盖范围：** 当前能力集中在分析查询，并未涵盖所有 PostgreSQL 扩展特性、冷门类型和用户自定义函数；上线前仍需结合实际业务验证 MVCC 快照、并发写入、权限与 worker 生命周期。

## 不支持（由原生 PostgreSQL 执行）

以下查询不会进入 pg_yaap，直接走原生 PostgreSQL：

- **DML、DDL、包装查询的 Utility 语句与行锁：** `INSERT`、`UPDATE`、`DELETE`、`MERGE`、DDL、内部包含查询的 Utility 语句（如 `CREATE TABLE AS`、`CREATE MATERIALIZED VIEW`、`COPY (SELECT ...)`）、数据修改型 CTE，以及 `FOR UPDATE` / `FOR SHARE` 行级锁。
- **安全策略：** 行级安全策略（`RLS`）与 `security_barrier` 视图。
- **非堆表与 MVCC 系统列：** 非堆表存储引擎（Table AM）、外部表（FDW）、未填充的物化视图、序列，以及 MVCC 系统列（`xmin`、`xmax`、`cmin`、`cmax`）。
- **函数与表值函数（SRF）：** `VOLATILE` 与 `PARALLEL UNSAFE` / `PARALLEL RESTRICTED` 函数；通用集合返回函数（`SRF`、`FROM func(...)`、`LATERAL unnest(...)`）。
- **特殊游标选项：** `SCROLL`、`NO SCROLL`、`INSENSITIVE`、`ASENSITIVE`、`WITH HOLD`、`BINARY`、`FAST_PLAN`，以及 `BACKWARD` / `REWIND` / `MARK-RESTORE` 扫描模式。
- **域类型、嵌套数组、超大规模非内连接图与排序规则：** 带约束的域类型（`CoerceToDomain`）、嵌套二维 `ARRAY_AGG`、`pg_yaap.numeric_mode = 'bounded'` 下显式声明超出 `precision <= 38, 0 <= scale <= 18` 的 `NUMERIC(p, s)`（以及 `'bounded'` 模式下的无约束 `NUMERIC` generic 预编译参数和定点输出小数位超过 18 的 `DECIMAL` 乘法）、超过 63 个关系且包含非 `INNER` Join 的可重排连接图，以及基于非确定性 ICU 排序规则的哈希、分组、去重、Join 与排序。

## 查询接入与错误处理

不在支持范围内的查询会在接入**前**直接走原生 PostgreSQL；一旦交由 pg_yaap 执行，运行时错误会直接上报。作为实验阶段软件，查询能跑完本身并不保证所有边界场景下结果集都与 PostgreSQL 完全一致，差分与随机化正确性测试仍在持续推进。如需在当前会话后续规划和缓存预编译计划中绕过 pg_yaap（已打开的游标 Portal 仍按打开时的计划执行完毕），运行 `SET pg_yaap.enabled = off;`。
