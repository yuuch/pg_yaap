# 在离线 Linux 上构建和安装 pg_yaap

本文说明如何把当前 pg_yaap 源码带到离线 Linux 主机，在其上用 Meson 构建 Release 扩展并安装到指定 PostgreSQL 18+ 实例。GitHub Actions 的构建流程见 [pg_yaap-ci.yml](../.github/workflows/pg_yaap-ci.yml)。

## 制作包含 PostgreSQL 源码的离线包

如果离线机器上还没有 PostgreSQL 安装，可把 PostgreSQL 源码和插件源码一起打包。默认假设 pg_yaap 位于 PostgreSQL checkout 的 `contrib/pg_yaap`：

```bash
./scripts/make_offline_bundle.sh --output /path/to/pg_yaap-offline.tar.gz
```

也可以显式指定 PostgreSQL 源码树：

```bash
./scripts/make_offline_bundle.sh \
  --postgres-src /path/to/postgres \
  --output /path/to/pg_yaap-offline.tar.gz
```

该归档仅包含源码和构建脚本，不带 `.git` 历史、构建产物或数据集。PostgreSQL 源码版本由你打包时的 checkout 决定（要求 PostgreSQL 18+）。归档本身不含编译器、系统库或 LLVM 二进制包，这些 Linux 依赖仍需预先放入离线系统/本地包仓库。

在 Linux 上解包并一次性构建安装：

```bash
tar -xzf pg_yaap-offline.tar.gz
cd pg_yaap-offline
./pg_yaap/scripts/build_postgres_and_yaap.sh --prefix "$HOME/pgsql-yaap"
```

此脚本用 Meson `release` 构建 PostgreSQL（ICU、Readline 默认启用；`ENABLE_LLVM=1` 时同时启用 LLVM），安装到指定 prefix，再构建并安装扩展。默认 `ENABLE_LLVM=1`，因此离线机器需具备 `llvm-config` 及 LLVM 开发包；若不需要 LLVM/JIT 或目标环境没有 LLVM，可执行 `ENABLE_LLVM=0 ...`，此时 PostgreSQL 与扩展均以无 LLVM 配置构建。可用 `JOBS=8` 控制并行度。构建依赖按 PostgreSQL 官方要求准备，包括 C/C++20 工具链、Meson/Ninja、Bison/Flex、Perl/Python、Readline、zlib、OpenSSL、XML/XSLT、ICU、Tcl 等开发包。

运行新安装的 PostgreSQL：

```bash
"$HOME/pgsql-yaap/bin/initdb" -D "$HOME/pgsql-yaap/data"
"$HOME/pgsql-yaap/bin/pg_ctl" -D "$HOME/pgsql-yaap/data" \
  -l "$HOME/pgsql-yaap/server.log" start
"$HOME/pgsql-yaap/bin/psql" -d postgres \
  -c "LOAD 'pg_yaap'; SHOW pg_yaap.enabled;"
```

需要自动加载时，在 `$HOME/pgsql-yaap/data/postgresql.conf` 加入 `shared_preload_libraries = 'pg_yaap'` 并重启。TPC-H 数据仍是可选项，只在执行 TPC-H 查询或基准时需要。

## 先明确需要什么

扩展是针对一个**已经安装好的 PostgreSQL 18+ 实例**单独编译的。只构建扩展时不需要 PostgreSQL 内核源码，也不需要 Linux 内核源码；需要的是与目标服务端匹配的 `pg_config`、PostgreSQL server headers（至少包含 `pg_config.h`）和 PostgreSQL 运行时。

| 项目 | 是否需要 | 说明 |
|---|---|---|
| pg_yaap 源码 | 必需 | 当前仓库完整源码。 |
| PostgreSQL 18+ 服务端安装 | 必需 | 必须是目标 Linux 上运行的 PostgreSQL 18+。扩展链接到该实例的头文件与符号。 |
| `pg_config` 与 server development headers | 必需 | 使用目标实例对应版本的 `pg_config`（如 PGDG 的 `postgresql-server-dev-18` 包）。 |
| C/C++20 编译器、Meson、Ninja | 必需 | 支持 C++20 的 `g++` 或 `clang++`、Meson、Ninja。 |
| PostgreSQL 内核源码 | 仅离线自编译 PostgreSQL 时需要 | 如果目标机已有 PostgreSQL 安装，只需 `pg_config` 和 server headers，无需内核源码。 |
| LLVM 开发包（可选） | 仅构建可选 JIT provider 时需要 | `pg_yaap` 的 LLVM deform JIT 已解耦为独立可选模块 `yaap_llvmjit.so`，由 Meson 选项 `-Djit=auto\|enabled\|disabled` 控制，**与 PostgreSQL 自身是否启用 LLVM 无关**；`pg_yaap.so` 本身不直接链接 LLVM。未安装 LLVM 时默认跳过 `yaap_llvmjit.so`，运行时自动回退至 Generic deformer。 |
| TPC-H 数据 | 运行插件不需要 | 只在复现分析查询或基准时需要。普通加载验证不需要业务数据。 |

CI（[`.github/workflows/pg_yaap-ci.yml`](../.github/workflows/pg_yaap-ci.yml)）在 Ubuntu 24.04 上直接安装 PGDG PostgreSQL 18 软件包，分别验证带可选 `yaap_llvmjit.so`（`-Djit=enabled`）和无 LLVM（`-Djit=disabled`）两种构建。如果目标主机已有 PostgreSQL，直接指向该实例的 `pg_config` 编译扩展即可。

## 离线准备

在有网络的同架构/同发行版机器上，或从内部镜像准备以下内容并传入离线环境：

1. pg_yaap 源码归档或 Git checkout（包括完整 `src/`、`meson.build`、`meson_options.txt`、control 和 SQL 文件）。
2. 目标 Linux 上安装的 PostgreSQL 18+ 及对应版本的 server development headers 包；确认 `pg_config --version` 与运行中的服务端主版本一致。
3. 编译工具链与基础工具：支持 C++20 的 `g++`/`clang++`、Meson、Ninja、`grep`、`sed`。
4. 若需要启用可选的 LLVM deform JIT（`yaap_llvmjit.so`）：准备 LLVM 18–22 开发包（`llvm-config`、headers 及 ORC/Core/Native 库）和运行期 `libLLVM` 动态库。若不需要 JIT，则无需任何 LLVM 依赖，配置时可显式传入 `-Djit=disabled`。
5. 若 PostgreSQL 是自编译安装，需把整个安装前缀及依赖运行库带到目标机；只拷贝 `pg_yaap.so` 不够。

**架构与 ABI：** 仓库默认不强制启用 `-march=native`（[`meson_options.txt`](../meson_options.txt) 中 `march` 默认为空），可通过 `-Dmarch=<arch>` 显式指定：
- **跨机器分发**：传入可移植基线，如 `-Dmarch=x86-64-v2` 或 `-Dmarch=armv8-a`（或留空采用编译器默认基线）。
- **本机极限性能 / 基准测试**：传入 `-Dmarch=native`，但产物仅限同代或更新的同架构 CPU 使用。
- 扩展必须与目标 PostgreSQL 的主版本和头文件匹配，不可跨 PostgreSQL 主版本复用。

## 一键 Release 构建与安装

从源码根目录执行（或在任意目录用脚本绝对路径）：

```bash
chmod +x scripts/build_install.sh
./scripts/build_install.sh --pg-config /opt/postgres/bin/pg_config
```

若 `pg_config` 已在 `PATH`：

```bash
./scripts/build_install.sh
```

脚本会检查 server header 与必要工具，自动探测可用的 `llvm-config`（若不存在则自动无 JIT 构建 `pg_yaap.so`），运行 `meson setup`（`buildtype=release`）、`meson compile` 和 `meson install`。默认构建目录为仓库中的 `build-release-pg<主版本>`；可用 `--build-dir` 或 `BUILD_DIR` 更改。需要管理员权限写入 PostgreSQL 安装目录时，脚本会调用 `sudo`；也可以用安装目录所有者或 root 运行。

也可设置环境变量：

```bash
PG_CONFIG=/opt/postgres/bin/pg_config \
LLVM_CONFIG=/opt/llvm/bin/llvm-config \
BUILD_DIR=/var/tmp/pg_yaap-build \
./scripts/build_install.sh
```

如需自定义 `-Djit=disabled` 或 `-Dmarch=x86-64-v2` 等选项，可直接调用 Meson：

```bash
meson setup build \
  -Dpg_config=/opt/postgres/bin/pg_config \
  -Dbuildtype=release \
  -Djit=auto \
  -Dmarch=x86-64-v2
meson compile -C build
meson install -C build
```

## 让 PostgreSQL 加载 pg_yaap

安装成功后，先用 SQL 会话临时加载并验证：

```bash
/opt/postgres/bin/psql -d postgres
```

```sql
LOAD 'pg_yaap';
SHOW pg_yaap.enabled;
```

`LOAD` 只影响当前会话。`pg_yaap.enabled` 默认为 `on`，可在会话中按需设置并发与内存参数：

```sql
LOAD 'pg_yaap';
SET pg_yaap.parallel_max_workers = 4;
```

要让所有新连接自动加载，在 `postgresql.conf` 中配置：

```conf
shared_preload_libraries = 'pg_yaap'
```

随后重启 PostgreSQL（修改 `shared_preload_libraries` 必须重启）。需要按工作负载或角色控制时，可在配置文件、数据库、用户或会话级设置 `pg_yaap.enabled`、`pg_yaap.routing_mode` 等参数（完整列表见[配置参考](configuration.md)）。首次启用建议先用 `LOAD` 在单独会话验证，再配置预加载。

基本服务控制示例（路径按实际安装和数据目录替换）：

```bash
/opt/postgres/bin/pg_ctl -D /var/lib/postgresql/data restart
/opt/postgres/bin/psql -d postgres -c "LOAD 'pg_yaap'; SHOW pg_yaap.enabled;"
```

**注意：** `CREATE EXTENSION pg_yaap` 不是必要步骤。扩展核心通过加载共享库注册 hooks；`CREATE EXTENSION pg_yaap` 会执行 `LOAD` 并注册辅助函数 `yaap_jit_available()`。

## 常见问题

- **找不到 `pg_config.h`**：安装与目标 PostgreSQL 同主版本的 server development headers，并确认选中了正确的 `pg_config`。
- **提示找不到 `llvm-config`**：仅在显式指定 `-Djit=enabled` 或 `build_postgres_and_yaap.sh` 中 `ENABLE_LLVM=1` 时才会报错。如无需 LLVM deform JIT，传入 `-Djit=disabled`（或 `ENABLE_LLVM=0`）即可。
- **PostgreSQL 启动时找不到 `pg_yaap`**：确认用同一 `pg_config` 安装；检查 `pg_config --pkglibdir` 下的 `pg_yaap.so`，并查看 PostgreSQL 日志。
- **JIT 运行时提示不可用**：检查 `pg_config --pkglibdir` 下是否存在 `yaap_llvmjit.so`，并执行 `ldd <pkglibdir>/yaap_llvmjit.so` 确认目标机具备对应版本的 `libLLVM` 动态库（`pg_yaap.so` 本身不依赖 `libLLVM`）。
- **跨机器 `Illegal instruction`**：若构建时显式传入了 `-Dmarch=native`，产物依赖构建机指令集；请改用 `-Dmarch=x86-64-v2` / `-Dmarch=armv8-a` 或留空重新编译。
