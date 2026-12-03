# pg_yaap 计算 Kernel 模板化与向量化实施文档

- **适用基线**：`refactor/core-host-adapter` 分支（4 层架构：`src/core/`、`src/adapter/postgres/`、`src/executor/`、`src/extension/`）。
- **目标**：把散落各处的计算 Kernel 收敛成一套简单的模板化执行框架，同时让 ARM64 和 x86_64 都能稳定获得 SIMD 加速。
- **核心原则**：
  1. **动态分派放在循环外，循环内只做静态计算。**
  2. **不写任何手写 SIMD intrinsic，向量化完全交给编译器。** 我们只负责把循环写成编译器能向量化的形式，并用编译器报告和 microbenchmark 兜底。

---

## 1. 现状

### 1.1 计算代码分散在 5 个地方，写法互不统一

| 位置 | 负责的计算 | 写法 | 向量化情况 |
|---|---|---|---|
| `src/core/functions/kernels/*.cpp`（约 5,400 行） | Projection 中的算术、比较、Cast、字符串、日期、三值布尔 | 虚基类 `NativeScalarFunction::Execute` 加 `EvalBatchArena` 虚接口 | 依赖编译器自动向量化，但很多路径在循环里逐行调虚函数，实际上没法向量化 |
| `src/executor/engine/parallel/pipeline/filter_eval.cpp` | Filter、HashJoin 非等值条件里的比较、`LIKE`、布尔、`IS NULL` | `switch (FilterStepOp)` 加 64 行位图 | 手写 ARM NEON；x86 上是标量 |
| `physical_seq_scan.cpp` | 扫描下推的列-常量比较 | 写在扫描流程里 | 标量加软件预取 |
| `aggregate_hash_table.cpp`、`tuple_data_ops.cpp` 等算子私有代码 | 哈希 salt 探测、key 相等比较、聚合累加 | 写在算子内部 | 部分手写 ARM NEON |
| `data_chunk.hpp` | null 字节转位图 | 工具函数 | 手写 NEON 和 SSE2，另有一条 SWAR 标量路径 |

### 1.2 主要问题

1. **热循环里有虚函数调用。** `src/core/meson.build` 已经开了 `-O3 -ftree-vectorize -funroll-loops -fno-math-errno`，但 `control_kernels.cpp`、`comparison_kernels.cpp`（`ExecuteScalarCmp`）、`arithmetic_kernels.cpp` 的一元运算和非 Dense 二元运算、`cast_kernels.cpp` 等，都在 `ForEachActiveRow` 里逐行调用 `arena.IsConstant()`、`arena.TryInt32Slot()`、`arena.EnsureInt32Slot()`。编译器无法内联，也就无法向量化。
2. **样板代码大量重复。** 几乎每个 kernel 类都手写了同一套逻辑：两边都是常量时折叠、`ClearConstant`、`EnsureMaterializedFlat`、NULL 传播、Dense 快速路径、`ForEachActiveRow` 慢路径。
3. **手写 SIMD 只照顾了 ARM64。** 手写 intrinsic 分布在 4 个文件里，其中 `filter_eval.cpp`、`aggregate_hash_table.cpp`、`tuple_data_ops.cpp` 只有 NEON 分支，在 x86_64 服务器上都退回标量。
4. **Projection 和 Filter 重复实现同一套语义。** `string_kernels.cpp` 的 `MatchSqlLikePattern` 和 `filter_eval.cpp` 的 `SqlLikeToken` 是两套 `LIKE` 实现；整数比较和三值布尔也各写了一份。

---

## 2. 为什么不写手写 SIMD

### 2.1 现有 4 处手写 intrinsic 都可以用普通 C++ 替代

| 位置 | 现在做什么 | 替代写法 | 预计性能差异 |
|---|---|---|---|
| `data_chunk.hpp:21-104`（`SimdMoveMaskNonZeroU8x16`、`PackNonZeroBytes64`） | null 字节转位图；判断 64 字节里是否有非零 | 判断“是否有非零”改成 OR 归约，编译器一定能向量化。转位图直接用文件里**已有**的 `SwarPackNonZeroBytes8`（`data_chunk.hpp:47-66`），它已经能处理非 0/1 的字节 | 基本为 0 |
| `filter_eval.cpp:184-325`（`EvalSimdCmpConstWord`、`EvalSimdCmpVarWord`） | 64 行比较后打包成 `uint64_t` 位图 | 拆两步：先比较写进 `uint8_t tmp[64]`（编译器能稳定向量化），再用 SWAR 打包 | 单函数可能慢 10–30%，在整条查询里基本测不出来；x86 从标量变成 SSE2/AVX2 后反而更快 |
| `tuple_data_ops.cpp:1720-1795` | 4 路 `uint32` 和 2 路 `uint64` 的 key 相等比较 | `eq &= (a[i] == b[i])` 定长小循环 | 基本为 0 |
| `aggregate_hash_table.cpp:215-243` | 2 路 NEON 查 salt 和空槽 | 直接用普通标量。现在的写法每次先把两个值拷到栈上再 load，2 路 NEON 本来就没什么收益 | 大概率为 0，甚至可能更快 |

### 2.2 去掉之后的好处

- **只维护一份代码。** ARM64 和 x86_64 用同一份 C++，不再有 `#if defined(__aarch64__)` / `#elif defined(__SSE2__)` 分支，也不会再出现“只写了 NEON、x86 退回标量”的情况。
- **x86 反而第一次能用上 SIMD。** 编译器会按目标平台生成 SSE2 或 AVX2 指令。
- **以后支持新指令集不用改代码。** AVX-512、SVE、RISC-V V 都只需要换编译参数。
- **代码更好读。** 算子文件里不再出现 `<arm_neon.h>` 或 `<emmintrin.h>`。

### 2.3 代价和应对

| 代价 | 应对 |
|---|---|
| 位图打包是编译器自动向量化最弱的一环，像 `mask \|= (uint64_t)(a[i] < c) << i` 这种写法 GCC 基本不会向量化 | 用两步法：先比较写成字节（能向量化），再用 SWAR 打包（每 8 行只要一次乘法和两次移位），见第 4.5 节 |
| 编译器升级可能让某个循环突然不再向量化，而且不报错 | 在 CI 里打开向量化报告，盯住关键循环；保留 kernel 级 microbenchmark 做性能回归，见第 6 节 |
| x86_64 默认只生成 SSE2（`meson.build` 里 `march` 默认为空） | 默认保持 SSE2；需要 AVX2 时，只给少数最热的模板实例加 `target_clones`，见第 4.6 节 |
| SSE2 没有 int64 比较指令（`pcmpgtq` 要到 SSE4.2 才有） | 编译器会模拟或退回标量，结果正确，只是纯 SSE2 构建下 int64 比较提速有限。可以接受，不值得为它写 intrinsic |

---

## 3. 目标架构

不新建计算目录，直接在 `src/core/` 里演进现有的 `ExprProgram` 和 `kernels/`：

```text
ExprProgram / PhysicalFilter / PhysicalSeqScan
                    │
                    ▼
  批量分派（循环外）：按 NativeKernelId 查静态函数指针表，或按 Op 做一次 switch
                    │
                    ▼
  InputView<T> / OutputView<T>：在循环外一次性取出裸指针，之后循环内不再碰 arena
                    │
        ┌───────────┴──────────────────┐
        ▼                              ▼
  通用模板执行器（编译器向量化）      专用 Kernel（不套通用模板）
  - UnaryExecute<Op, In, Out>        - Wide128 Decimal（整批溢出预检）
  - BinaryExecute<Op, L, R, Out>     - 三值 AND/OR、CASE/COALESCE
  - BinaryExecuteChecked<Op, T>      - LIKE / Substring / DateTrunc
  - CompareToMask64<Op, T>（Filter）  - 哈希探测、Deform JIT
```

约束：

- **不新增 PG 依赖。** 模板执行器、标量 Op、位图工具都放在 `src/core/`，继续通过 `scripts/check_layer_deps.sh` 检查。
- **Projection 和 Filter 共享底层，不共享数据流。** Projection 输出 Boolean 列，Filter 输出 64 行位图或 Selection Vector。两者共用同一组比较 Op、`bitmask_util.hpp` 和 `like_match.hpp`，但不要让 Filter 先生成完整的 Boolean 列再转 Selection。
- **控制模板实例化数量。** `FunctionBinder` 在绑定阶段已经为跨宽度运算插入了显式 `Cast`（例如 `int2 + int4` 会先统一成 `int32`），所以模板只需要按几种物理存储类型实例化：`int32_t`、`int64_t`、`uint32_t`、`double`，不需要 `T1 × T2 → T3` 的组合矩阵。

---

## 4. 实现设计

### 4.1 目录组织

```text
src/core/
├── util/
│   └── bitmask_util.hpp           # 新增：纯 C++ 位图工具（SWAR 打包、OR 归约），不含任何 intrinsic
└── functions/
    ├── function_registry.hpp/.cpp # 简化为 NativeKernelId -> KernelFn 静态函数指针表
    └── kernels/
        ├── kernel_common.hpp      # 新增 InputView<T> / OutputView<T>
        ├── unary_executor.hpp     # 新增：UnaryExecute
        ├── binary_executor.hpp    # 新增：BinaryExecute / BinaryExecuteChecked / CompareToMask64
        ├── like_match.hpp         # 新增：Projection 和 Filter 共用的 LIKE 匹配
        ├── arithmetic_kernels.cpp # Int32 / Int64 / F64 改用模板；Decimal 保留专用实现
        ├── comparison_kernels.cpp # 数值比较改用模板（加 NaN 整批预检）；字符串保留专用实现
        ├── cast_kernels.cpp       # 定长 Cast 改用 UnaryExecute；冷门文本 Cast 评估是否交给 PG
        ├── control_kernels.cpp    # BoolNot / IsNull 改用模板；And / Or 保留专用实现
        ├── datetime_kernels.cpp   # 保留专用实现，循环前取出裸指针
        └── string_kernels.cpp     # 改用 like_match.hpp，循环前取出裸指针
```

`bitmask_util.hpp` 和 `like_match.hpp` 都是 header-only，且不依赖 PG，`src/executor/` 下的 `data_chunk.hpp`、`filter_eval.cpp` 可以直接 include。

### 4.2 在循环外取出裸指针：`InputView<T>` / `OutputView<T>`

不需要推翻 `EvalBatchArena`，只要在进入计算循环之前一次性取出裸指针：

```cpp
namespace yaap::core::kernels {

template <typename T>
struct InputView {
    const T* __restrict data = nullptr;
    const uint8_t* __restrict nulls = nullptr;
    T const_val{};
    bool is_const = false;
    bool is_const_null = false;
    bool has_nulls = false;   // 用 memchr 预先检查，没有 NULL 时循环里就不用逐行判断
};

template <typename T>
struct OutputView {
    T* __restrict data = nullptr;
    uint8_t* __restrict nulls = nullptr;
};

template <typename T>
InputView<T> ExtractInputView(EvalBatchArena &arena, const StepOperand &op, uint16_t count);

template <typename T>
OutputView<T> PrepareOutputView(EvalBatchArena &arena, const StepOperand &out);

} // namespace yaap::core::kernels
```

`ExtractInputView` 在循环外一次性处理：字典编码（按需 materialize）、常量判断、`EnsureNullsSlot`，以及用 `memchr` 检查有没有 NULL。

进入循环后只剩 `__restrict` 裸指针。循环内没有虚函数调用、没有 `StepOperand` 分支、不碰 `EvalBatchArena`，满足编译器自动向量化的所有前提。

### 4.3 模板执行器

只实现 `Unary` 和 `Binary`，**不实现 `Ternary`**：三元函数目前只有 `replace`、`substring` 等少数几个字符串函数，保留专用实现更清楚。

#### 4.3.1 标量 Op 的写法

```cpp
struct AddF64Op {
    static constexpr bool kCanThrow = false;
    static inline double Apply(double l, double r) noexcept { return l + r; }
};

struct LtOp {
    static constexpr bool kCanThrow = false;
    template <typename T>
    static inline uint8_t Apply(T l, T r) noexcept { return l < r; }
};
```

要求：

- 函数体对编译器可见（写在头文件里，`inline`）。
- 不读写 DataChunk，不遍历 Selection，不查 OID，不做运行时函数查找。
- 用 `kCanThrow` 声明这个运算会不会抛错，执行器据此选择路径。

#### 4.3.2 `BinaryExecute<Op, L, R, Out>` 的路径

```text
BinaryExecute<Op, L, R, Out>
 ├── 1. 常量 × 常量（无 mask 覆盖）  → 只算一次，输出常量 slot，不展开成 2048 行
 ├── 2. 任一侧是 NULL 常量            → 直接输出 NULL 常量（仅限 strict 函数）
 ├── 3. Dense 列 × 列                 → 无分支的连续数组循环（向量化主力）
 ├── 4. Dense 列 × 常量 / 常量 × 列   → 常量当作标量参与连续循环（向量化主力）
 └── 5. 有 Selection 或 mask          → 只遍历活跃行，仍然只用裸指针
```

`UnaryExecute` 结构相同，只有常量、Dense、Selection 三条路径。

**NULL 和向量化的关系：** 当 `Op::kCanThrow == false` 时，即使有 NULL，也可以先用 `PropagateBinaryNulls` 整批传播 NULL 字节，再对 `[0, count)` 整段做无分支计算。NULL 行算出来的是垃圾值，但它的 NULL 位已经置 1，不会被读到。`+ - *`、比较、定长转换都适用。这样就不需要在循环里写 `if (nulls[i] == 0)`，不会破坏向量化。

#### 4.3.3 整数溢出检查：`BinaryExecuteChecked<Op, T>`

PostgreSQL 要求整数 `+ - *` 溢出时报 `NUMERIC_OUT_OF_RANGE`。如果把 `if (overflow) throw` 写进循环，向量化就没了。做法是分两段：

```cpp
// 第 1 段：无分支计算，只累积“有没有溢出”
bool any_ov = false;
for (uint16_t i = 0; i < count; ++i)
    any_ov |= __builtin_add_overflow(lp[i], rp[i], &out[i]);

// 第 2 段：只有真的溢出才进来，按活跃行且非 NULL 精确定位后抛错
if (YAAP_UNLIKELY(any_ov)) {
    batch.ForEachActiveRow(ctx, [&](uint16_t r) {
        if (out_nulls[r] == 0) {
            T tmp;
            if (__builtin_add_overflow(lp[r], rp[r], &tmp))
                Op::ThrowOverflow();
        }
    });
}
```

第 2 段要按“活跃行且非 NULL”重新判断，因为被过滤掉的行或 NULL 行里的垃圾值可能会触发假溢出。

可选优化：复用 `kernel_common.hpp` 里已有的 `MaxSignMagnitudeFold`，先算出整批值的最大位宽。如果能确定整批都不会溢出（比如 int64 乘法两边都不超过 31 位），就直接走 `out[i] = lp[i] * rp[i]`，编译器会生成纯 SIMD 乘法，吞吐比带溢出标志的版本高 2–3 倍。

#### 4.3.4 浮点比较：先整批检查 NaN

PostgreSQL 的 `float8` 比较规定 `NaN == NaN` 为真，且 `NaN` 大于任何非 NaN 值，这和 IEEE-754 默认行为不同。每行调用 `CompareDoublePg` 会引入分支，阻断向量化。做法是先整批检查：

```cpp
inline bool BatchHasAnyNan(const double* __restrict p, uint16_t n) noexcept {
    uint8_t any = 0;
    for (uint16_t i = 0; i < n; ++i)
        any |= static_cast<uint8_t>(p[i] != p[i]);   // 只有 NaN 不等于自身
    return any != 0;
}
```

- 这个检查本身能被编译器完整向量化。
- 整批没有 NaN（分析型数据的常态）时，走纯比较循环 `out[i] = lp[i] < rp[i]`。
- 发现 NaN 时退回 `CompareDoublePg`，语义和 PostgreSQL 完全一致。
- 前提是**不要打开 `-ffast-math`**，否则编译器会假设没有 NaN，把 `p[i] != p[i]` 优化掉。现在只开了 `-fno-math-errno`，是安全的。

### 4.4 Filter 用的比较：`CompareToMask64<Op, T>`

Filter 需要的是 64 行一个 `uint64_t` 位图，而不是 Boolean 列。用两步法实现，全程不写 intrinsic：

```cpp
template <typename Op, typename T>
inline uint64_t
CompareConstToMask64(const T* __restrict data, T rhs) noexcept
{
    // 第 1 步：比较结果写成字节，编译器能稳定向量化
    alignas(64) uint8_t tmp[64];
    for (int i = 0; i < 64; ++i)
        tmp[i] = Op::Apply(data[i], rhs);      // 结果是 0 或 1

    // 第 2 步：SWAR 打包成位图
    return bitmask_util::PackBoolBytes64(tmp);
}
```

列 × 列比较（`CompareVarToMask64`）写法相同。最后不满 64 行的尾部用普通标量循环处理。

它替代 `filter_eval.cpp:184-325` 的 NEON 实现，并且和 Projection 的 `BinaryExecute` 共用同一组比较 Op（`LtOp`、`EqOp` 等），语义只维护一份。

### 4.5 `bitmask_util.hpp`：纯 C++ 位图工具

只放两类函数，替代 `data_chunk.hpp` 和 `filter_eval.cpp` 里的手写 intrinsic：

```cpp
namespace yaap::core::bitmask_util {

// 8 个 0/1 字节打包成 8 位：每 8 行一次乘法加一次移位
inline uint8_t PackBoolBytes8(uint64_t x) noexcept {
    return static_cast<uint8_t>((x * 0x0102040810204080ULL) >> 56);
}

// 64 个 0/1 字节打包成 64 位
inline uint64_t PackBoolBytes64(const uint8_t* bytes) noexcept {
    uint64_t mask = 0;
    for (int g = 0; g < 8; ++g) {
        uint64_t x;
        std::memcpy(&x, bytes + g * 8, 8);
        mask |= static_cast<uint64_t>(PackBoolBytes8(x)) << (g * 8);
    }
    return mask;
}

// 64 字节里是否有非零：OR 归约，编译器一定能向量化
inline bool AnyNonZero64(const uint8_t* bytes) noexcept {
    uint8_t acc = 0;
    for (int i = 0; i < 64; ++i)
        acc |= bytes[i];
    return acc != 0;
}

} // namespace yaap::core::bitmask_util
```

注意：

- `PackBoolBytes8` 要求每个字节**严格是 0 或 1**。比较 Op 的输出可以保证这一点。
- 对于不能保证 0/1 的输入（比如 `data_chunk.hpp` 里的 null 字节），继续用已有的 `SwarPackNonZeroBytes8`，它会先把非零字节规整成 0/1，再打包。迁移时把它一并挪进 `bitmask_util.hpp`。
- 乘法打包依赖小端序。`SwarPackNonZeroBytes8` 已经用 `__BYTE_ORDER__` 做了判断，新函数沿用同样的保护，大端平台走逐字节的标量路径。

迁移完成后，全仓删除所有 `#include <arm_neon.h>`、`#include <emmintrin.h>`，以及 `SimdMoveMaskNonZeroU8x16`、`EvalSimdCmpConstWord`、`EvalSimdCmpVarWord`、`NeonMaskEqU64x2`。

### 4.6 x86_64 的指令集基线

`meson.build:104-113` 里 `march` 默认为空，所以 x86_64 上编译器只会生成 SSE2。ARM64 上 NEON 是基线，不受影响。

| 方案 | 做法 | 适用场景 |
|---|---|---|
| **默认（推荐）** | 维持 SSE2 基线，不加参数 | 要分发二进制的场景。SSE2 对这些算子已经能拿到大部分收益 |
| **自行部署** | 构建时加 `-Dmarch=native` 或 `-Dmarch=x86-64-v3` | 部署机型确定的场景，直接拿到 AVX2 |
| **分发二进制但想要 AVX2** | 只给最热的几个模板实例（比较、算术的 Dense 路径、`CompareToMask64`）加 `__attribute__((target_clones("avx2","default")))`，运行时自动选版本 | 仍然不写 intrinsic。这个属性只在 Linux（GCC/Clang）上可用，macOS 上需要用宏关掉 |

建议先用默认方案上线，等 microbenchmark 证明 AVX2 确实有明显收益后再考虑 `target_clones`。

### 4.7 写法约束

去掉手写 SIMD 之后，性能完全取决于循环是否写得干净。迁移和代码评审时按这几条检查：

1. 循环里只出现 `const T* __restrict` 和 `T* __restrict` 裸指针，没有虚函数调用、没有 `arena->`、没有 `StepOperand` 分支。
2. 热循环里没有 `throw`，也没有提前 `break`。溢出检查用第 4.3.3 节的两段式写法。
3. NULL 先整批传播，再对 `[0, count)` 整段做无分支计算（仅限不会抛错的运算）。
4. 浮点比较先整批检查 NaN。
5. 输出写成 `uint8_t` 的 0/1，不要在循环里直接拼位图。
6. 循环次数用 `uint16_t count` 或编译期常量（例如 64），不要用每次迭代都会变的条件。
7. 不打开 `-ffast-math`。
8. 本身就无法向量化的场景（哈希探测、链表遍历、gather、早退搜索）保持简单标量，不必强求。

### 4.8 分派层简化：`NativeKernelId -> KernelFn`

配合模板执行器，把 `src/core/functions/` 的面向对象包装去掉：

```cpp
using KernelFn = void (*)(EvalCtx &, EvalBatch &, const SerializedExprStep &, const ExprProgram &);

struct NativeKernelMeta {
    KernelFn fn = nullptr;
    FunctionProperties props{};
};
// 以 static_cast<size_t>(NativeKernelId) 为下标直接访问
```

- 删除 30 多个继承 `NativeScalarFunction` 的类，以及生产代码没有用到的 `FunctionSignature::Matches` 和 `FindBySignature`。
- `ExprProgram::ResolveBindings` 仍然是 O(1) 查表，`PgScalarFunction` 不受影响。
- 新增一个普通标量函数只需要两步：写一个几行的 Op 结构体，在表里加一行。

---

## 5. 性价比分层

| 层级 | 覆盖的算子 | 做法 | 性价比 |
|---|---|---|---|
| **第 1 层：模板化，交给编译器向量化** | Int32 / Int64 / Float64 算术；Int32 / Int64 / UInt32 / Float64 比较；定长数值 Cast（整数互转、整数与浮点互转、浮点互转、Date 与 Timestamp 互转）；`BoolNot`、`IsNull`、`IsNotNull` | `InputView` 加 `UnaryExecute` / `BinaryExecute` / `BinaryExecuteChecked` | **最高**：约 250 行模板替代 2,000 行以上的重复代码；去掉逐行虚调用，ARM64 和 x86_64 都能向量化 |
| **第 2 层：去掉手写 intrinsic** | `data_chunk.hpp` 的位图转换、`filter_eval.cpp` 的 64 行比较位图、`tuple_data_ops.cpp` 的 key 比较、`aggregate_hash_table.cpp` 的 salt 探测 | 改成 `CompareToMask64`、`bitmask_util.hpp` 和普通标量循环 | **高**：只维护一份代码，x86 第一次用上 SIMD；ARM64 上局部可能有个位数到 30% 的单函数退化，需要 benchmark 确认对整条查询的影响 |
| **第 3 层：保留专用实现** | Decimal / Wide128（带 `SignMagnitudeBits` 溢出预检）、三值 `BoolAnd` / `BoolOr`、`CASE` / `COALESCE`、`LIKE` / `Substring` / `DateTrunc`、HashAgg、HashJoin、Deform JIT | 保留专用 kernel，但循环前统一用 `InputView` 取出裸指针；`LIKE` 抽成 `like_match.hpp` 两边共用 | **中到高**：避免为了统一而牺牲已有的专用算法，或破坏三值逻辑和短路求值语义 |
| **第 4 层：交给 `PgScalarFunction`** | 低频的文本解析和格式化 Cast（字符串与浮点、数值互转等）、低频字符串函数（`btrim`、`ltrim`、`rtrim`、`replace` 等） | benchmark 确认不是热点后，从 native kernel 中移除，自动走现有的 `PgScalarFunction`（已有常量折叠和字典去重） | **高（减少负担）**：预计减少 1,500–2,500 行代码，并且语义自动与 PG 18/19/20 保持一致 |

---

## 6. 实施步骤

每个阶段都能单独测试、单独合入。

### 阶段 1：搭骨架，迁移算术和比较（收益最大）

- 新增 `unary_executor.hpp`、`binary_executor.hpp`，在 `kernel_common.hpp` 里加入 `InputView` / `OutputView`。
- 迁移 `arithmetic_kernels.cpp` 中的 Int32 / Int64 / Float64，以及 `comparison_kernels.cpp` 中的 Int32 / Int64 / UInt32 / Float64（含 NaN 整批预检）。
- 新增 `tests/yaap_kernel_bench.cpp`，在迁移**之前**先跑一遍记录基线。
- 验收：`yaap_core_unit` 全部通过；向量化报告确认所有 Dense 路径都被向量化；microbenchmark 与基线对比没有退化。

### 阶段 2：迁移 Cast 和 Control，简化分派层

- 迁移 `cast_kernels.cpp` 中的定长数值和日期 Cast，以及 `control_kernels.cpp` 中的 `BoolNot`、`IsNull`、`IsNotNull`。
- 其余专用 kernel（`BoolAnd/Or`、`DateAdd/Extract`、字符串函数）统一改成循环前用 `InputView` 取裸指针。
- 把 `function_registry` 简化为 `NativeKernelId -> NativeKernelMeta` 静态表，删除 `NativeScalarFunction` 子类和签名匹配代码。
- 评估低频 Cast 和字符串 kernel，确认不是热点后交给 `PgScalarFunction`。

### 阶段 3：去掉手写 intrinsic，共享 LIKE

- 新增 `bitmask_util.hpp`；在 `binary_executor.hpp` 里实现 `CompareConstToMask64` / `CompareVarToMask64`。
- 按以下顺序替换手写 intrinsic，每替换一处都用 microbenchmark 在 ARM64 上和替换前对比：
  1. `aggregate_hash_table.cpp`（最简单，预计没有退化）
  2. `tuple_data_ops.cpp`
  3. `data_chunk.hpp`
  4. `filter_eval.cpp`（最热，最后替换，要重点对比 ARM64）
- 新增 `like_match.hpp`，合并两套 `LIKE` 实现。
- 验收：`rg "arm_neon|emmintrin|immintrin|_mm_|vld1q" src/` 结果为空。

### 阶段 4：两种架构上验收

- 在 ARM64（macOS / Graviton）和 x86_64（CI Docker）上分别跑 microbenchmark 和 TPC-H / ClickBench。
- 根据 x86_64 结果决定是否需要 `target_clones("avx2", "default")`。

---

## 7. 验证方案

### 7.1 编译器向量化报告（必须做，并接入 CI）

```bash
# Clang（macOS / Linux）
meson configure build -Dcpp_args='-Rpass=loop-vectorize -Rpass-missed=loop-vectorize -Rpass-analysis=loop-vectorize'
meson compile -C build

# GCC（Linux）
meson configure build -Dcpp_args='-fopt-info-vec-optimized -fopt-info-vec-missed'
meson compile -C build
```

需要确认：

- `BinaryExecute` 的 Dense 列 × 列、Dense 列 × 常量两条路径报告 `vectorized loop`（向量宽度 2、4 或 8）。
- `UnaryExecute` 的定长 Cast、`BatchHasAnyNan`、`PropagateBinaryNulls`、`CompareToMask64` 的第 1 步、`AnyNonZero64` 都被向量化。
- 反汇编（`objdump -d` / `llvm-objdump -d`）中，热循环里没有间接调用（ARM64 的 `blr`、x86 的 `call *%rax`）。

建议在 CI 里维护一份“必须被向量化的循环”清单（按函数名匹配编译器报告），出现 missed 就报错。这是去掉手写 SIMD 之后防止性能悄悄退化的主要手段。

### 7.2 Kernel microbenchmark（不经过 PG，排除 IO 干扰）

新增 `tests/yaap_kernel_bench.cpp`，只链接 `yaap_core`，按 `batch_size = 2048` 测量每行耗时（ns/row）和吞吐（GB/s）。

| 维度 | 覆盖内容 |
|---|---|
| 算子 | `AddI32Checked`、`AddI64Checked`、`MulI64Checked`、`AddF64`、`CmpI32`、`CmpI64`、`CmpF64`、`CastI32ToI64`、`CastI32ToF64`、`BoolNot`、`IsNull`、`CompareConstToMask64`、`CompareVarToMask64`、`PackNonZeroBytes64` |
| 编码 | 列 × 列、列 × 常量、常量 × 列、常量 × 常量 |
| NULL 比例 | 0%、1%、50% |
| Selection 选择率 | 无 Selection、1%、10%、50%、90% |
| 边界 | 长度 1、7、15、63、64、2047、2048；含 NaN 与不含 NaN；原地输出（`out == lhs`） |

阶段 3 中每替换一处手写 intrinsic，都要在 ARM64 上对比替换前后的数据。性能回归门槛建议设为 ns/row 退化不超过 20%，超过就要分析原因再决定是否合入。

### 7.3 正确性

- **单元测试**：扩展 `tests/yaap_core_unit.cpp`，覆盖 `INT32_MIN/MAX`、`INT64_MIN/MAX`、溢出、除零、`NaN` / `-0.0` / `Inf`、长度 0/1/15/16/63/64/2048、Selection 和 mask 嵌套。
- **位图一致性**：扩展 `tests/data_chunk_vector_unit.cpp`，对随机输入比较新的 `PackBoolBytes64` / `CompareToMask64` 和逐行标量参考实现，结果必须逐位一致。
- **端到端**：`meson test -C build` 全部通过；对比重构前后 TPC-H（Q1、Q6、Q14、Q19 等计算密集型查询）和 ClickBench 的耗时，以及 `pg_yaap.so` 的体积变化。

---

## 8. 预期收益

1. **性能**：去掉 kernel 热路径上的逐行虚调用，算术、比较、Cast 都能被编译器向量化。x86_64 上 Filter 和 NULL 位图路径从标量变成 SSE2（可选 AVX2），不再只有 ARM64 有加速。
2. **代码量**：模板执行器、静态函数表、裁剪冷门 kernel，再加上删除全部手写 intrinsic，预计净减少 2,000–3,000 行。新增一个普通标量函数，从写一个上百行的类变成写一个几行的 Op 加一行表项。
3. **可维护性**：ARM64 和 x86_64 只有一份计算代码；以后支持新指令集只需要换编译参数。
4. **架构**：`src/core/` 继续保持不依赖 PG，不新增目录层级，也不引入重型抽象。
