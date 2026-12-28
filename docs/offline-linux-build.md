# 在离线 Linux 上构建和安装 pg_yaap

本文说明如何在离线 Linux 主机上用 Meson 构建 Release 版 `pg_yaap` 并安装到 PostgreSQL 18+ 实例（CI 流程见 [`.github/workflows/pg_yaap-ci.yml`](../.github/workflows/pg_yaap-ci.yml)）。

## 依赖要求

扩展针对**目标机已安装的 PostgreSQL 18+ 实例**单独编译，无需 PostgreSQL 或 Linux 内核源码（仅离线自编译 PG 时需要 PG 源码）：

| 项目 | 必需 | 说明 |
|---|---|---|
| `pg_yaap` 源码 | 是 | 完整仓库源码（`src/`、`meson.build`、`meson_options.txt`、control 与 SQL 文件）。 |
| PostgreSQL 18+ 与 server headers | 是 | 匹配目标实例主版本的 `pg_config` 与开发头文件（如 PGDG `postgresql-server-dev-18`）。 |
| C/C++20 工具链、Meson、Ninja | 是 | 支持 C++20 的 `g++`/`clang++`、Meson、Ninja、`grep`、`sed`。 |
| LLVM 18–22 开发包与 `libLLVM` | 可选 | 仅构建独立模块 `yaap_llvmjit.so` 时需要（`-Djit=auto\|enabled\|disabled`），与 PG 自身是否启用 LLVM 无关；`pg_yaap.so` 不直接链接 LLVM。 |
| PostgreSQL 源码 | 仅自编译 PG | 仅在目标机尚未安装 PG 18+ 时打包使用；需自行准备 PG 官方构建依赖（Bison/Flex/Readline/zlib/OpenSSL/ICU 等）。 |

## 方式 A：针对已有 PostgreSQL 构建安装

```bash
# 一键 Release 构建并安装（自动探测 llvm-config，无 LLVM 时跳过 yaap_llvmjit.so）
./scripts/build_install.sh --pg-config /opt/postgres/bin/pg_config

# 可选环境变量：PG_CONFIG、LLVM_CONFIG、BUILD_DIR（默认 build-release-pg<主版本>）
```

如需指定 `-Djit` 或 `-Dmarch`（[`meson_options.txt`](../meson_options.txt) 默认不启用 `-march=native`），直接调用 Meson：

```bash
meson setup build \
  -Dpg_config=/opt/postgres/bin/pg_config \
  -Dbuildtype=release \
  -Djit=auto \
  -Dmarch=x86-64-v2   # 跨机器分发用 x86-64-v2 / armv8-a；本机极限性能可用 native
meson compile -C build
meson install -C build
```

## 方式 B：离线打包 PostgreSQL 源码 + pg_yaap

```bash
# 在有源码的机器上打包（不含 .git、构建产物与数据集）
./scripts/make_offline_bundle.sh --output /path/to/pg_yaap-offline.tar.gz
# 可选：--postgres-src /path/to/postgres

# 在离线 Linux 上解包并一次性构建安装（无 LLVM 时传 ENABLE_LLVM=0；可用 JOBS=8）
tar -xzf pg_yaap-offline.tar.gz && cd pg_yaap-offline
./pg_yaap/scripts/build_postgres_and_yaap.sh --prefix "$HOME/pgsql-yaap"

# 初始化并启动
"$HOME/pgsql-yaap/bin/initdb" -D "$HOME/pgsql-yaap/data"
"$HOME/pgsql-yaap/bin/pg_ctl" -D "$HOME/pgsql-yaap/data" -l "$HOME/pgsql-yaap/server.log" start
```

自编译 PG 迁移至其他机器时，须带走整个安装前缀及依赖运行库。

## 加载与验证

- **单会话临时加载：** `LOAD 'pg_yaap'; SHOW pg_yaap.enabled;`（默认 `on`）。
- **全实例预加载：** 在 `postgresql.conf` 添加 `shared_preload_libraries = 'pg_yaap'` 并重启 PostgreSQL（完整参数见[配置参考](configuration.md)）。
- **`CREATE EXTENSION pg_yaap` 非必需：** 核心 hooks 通过共享库加载注册；`CREATE EXTENSION` 仅额外注册辅助函数 `yaap_jit_available()`。

## 常见问题

- **找不到 `pg_config.h`：** 安装与目标 PG 主版本匹配的 server development headers，并检查选用的 `pg_config`。
- **找不到 `llvm-config`：** 仅显式 `-Djit=enabled` 或 `ENABLE_LLVM=1` 时报错；不需要 JIT 时传 `-Djit=disabled` / `ENABLE_LLVM=0`。
- **启动找不到 `pg_yaap`：** 确认安装到同一 `pg_config --pkglibdir` 并检查 PostgreSQL 日志。
- **JIT 运行时不可用：** 检查 `<pkglibdir>/yaap_llvmjit.so` 及 `ldd` 下 `libLLVM` 动态库是否匹配（`pg_yaap.so` 不依赖 `libLLVM`）。
- **跨机器 `Illegal instruction`：** 构建时若传了 `-Dmarch=native`，请改用 `-Dmarch=x86-64-v2` / `-Dmarch=armv8-a` 或留空重编。
