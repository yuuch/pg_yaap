# syntax=docker/dockerfile:1

ARG UBUNTU_VERSION=24.04
ARG PG_MAJOR=19
ARG TPCGEN_VERSION=4.0.0
ARG PG_DUCKDB_VERSION=latest
# Optional benchmark & comparison components (0 or 1; default: all enabled)
ARG WITH_TPCH=1
ARG WITH_TPCDS=1
ARG WITH_PG_DUCKDB=1

# ==============================================================================
# Stage 1: Build pg_yaap against PGDG PostgreSQL (PG_MAJOR) on Ubuntu 24.04
# ==============================================================================
FROM ubuntu:${UBUNTU_VERSION} AS builder

ARG PG_MAJOR
ARG TARGETARCH
ARG YAAP_MARCH=""
ARG YAAP_VERSION=""

ENV DEBIAN_FRONTEND=noninteractive

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg \
      lsb-release \
      postgresql-common \
      build-essential \
      meson \
      ninja-build \
      pkg-config \
      zlib1g-dev \
      libxml2-dev \
      libzstd-dev \
      libedit-dev \
      ripgrep \
    && install -d /usr/share/postgresql-common/pgdg \
    && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
         https://www.postgresql.org/media/keys/ACCC4CF8.asc \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt noble-pgdg main" \
         > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
         "postgresql-${PG_MAJOR}" \
         "postgresql-server-dev-${PG_MAJOR}" \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

RUN set -euo pipefail; \
    PG_CONFIG="/usr/lib/postgresql/${PG_MAJOR}/bin/pg_config"; \
    "$PG_CONFIG" --version; \
    LLVM_VER=$(dpkg-query -W -f='${Depends}\n' "postgresql-server-dev-${PG_MAJOR}" \
      | grep -oE 'llvm-[0-9]+-dev' | head -n1 | grep -oE '[0-9]+' || true); \
    LLVM_CONFIG=""; \
    if [ -n "$LLVM_VER" ] && [ -x "/usr/bin/llvm-config-${LLVM_VER}" ]; then \
      LLVM_CONFIG="/usr/bin/llvm-config-${LLVM_VER}"; \
    else \
      LLVM_CONFIG=$(ls -1 /usr/bin/llvm-config-* 2>/dev/null | sort -V | tail -n1 || command -v llvm-config || true); \
    fi; \
    MARCH="${YAAP_MARCH}"; \
    if [ -z "$MARCH" ]; then \
      case "${TARGETARCH:-$(dpkg --print-architecture)}" in \
        amd64) MARCH="x86-64-v2" ;; \
        arm64) MARCH="armv8-a" ;; \
        *) MARCH="" ;; \
      esac; \
    fi; \
    MESON_ARGS=( \
      -Dbuildtype=release \
      "-Dpg_config=${PG_CONFIG}" \
    ); \
    if [ -n "$MARCH" ]; then \
      MESON_ARGS+=("-Dmarch=${MARCH}"); \
    fi; \
    if [ -n "${YAAP_VERSION}" ]; then \
      MESON_ARGS+=("-Dyaap_version=${YAAP_VERSION}"); \
    fi; \
    if [ -n "$LLVM_CONFIG" ]; then \
      MESON_ARGS+=("-Dllvm_config=${LLVM_CONFIG}"); \
    fi; \
    meson setup /tmp/yaap-build /src "${MESON_ARGS[@]}"; \
    meson compile -C /tmp/yaap-build; \
    meson test -C /tmp/yaap-build --print-errorlogs; \
    DESTDIR=/tmp/yaap-stage meson install -C /tmp/yaap-build; \
    SO_PATH="/tmp/yaap-stage$(${PG_CONFIG} --pkglibdir)/pg_yaap.so"; \
    strip --strip-unneeded "$SO_PATH"; \
    if ldd "$SO_PATH" | grep -qi "libLLVM"; then \
      echo "pg_yaap.so must not link libLLVM directly!" >&2; \
      ldd "$SO_PATH" >&2; \
      exit 1; \
    fi; \
    JIT_SO_PATH="/tmp/yaap-stage$(${PG_CONFIG} --pkglibdir)/yaap_llvmjit.so"; \
    SCAN_LIBS=("$SO_PATH"); \
    if [ -f "$JIT_SO_PATH" ]; then \
      strip --strip-unneeded "$JIT_SO_PATH"; \
      SCAN_LIBS+=("$JIT_SO_PATH"); \
    fi; \
    : > /tmp/yaap-stage/runtime-apt-deps.txt; \
    for target_so in "${SCAN_LIBS[@]}"; do \
      while IFS= read -r line; do \
        if echo "$line" | grep -q "not found"; then \
          echo "Unresolved shared library dependency in ${target_so}: $line" >&2; \
          exit 1; \
        fi; \
        lib_path=$(echo "$line" | sed -n 's/.*=>[[:space:]]*\(\/[^[:space:]]*\).*/\1/p'); \
        if [ -n "$lib_path" ]; then \
          real_path=$(readlink -f "$lib_path" 2>/dev/null || echo "$lib_path"); \
          for cand in "$lib_path" "$real_path" "/usr${lib_path}" "${lib_path#/usr}" "/usr${real_path}" "${real_path#/usr}"; do \
            pkg=$(dpkg -S "$cand" 2>/dev/null | head -n1 | cut -d: -f1 || true); \
            if [ -n "$pkg" ]; then \
              echo "$pkg" >> /tmp/yaap-stage/runtime-apt-deps.txt; \
              break; \
            fi; \
          done; \
        fi; \
      done < <(ldd "$target_so"); \
    done; \
    sort -u -o /tmp/yaap-stage/runtime-apt-deps.txt /tmp/yaap-stage/runtime-apt-deps.txt; \
    cat /tmp/yaap-stage/runtime-apt-deps.txt

# ==============================================================================
# Stage 2a (optional): Build tpcgen-cli (pruned when WITH_TPCH=0 && WITH_TPCDS=0)
# ==============================================================================
FROM rust:1-bookworm AS tpcgen-builder

ARG TPCGEN_VERSION

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/tmp/tpcgen-target \
    CARGO_TARGET_DIR=/tmp/tpcgen-target \
      cargo install --locked tpcgen-cli --version "${TPCGEN_VERSION}" --root /tmp/tpcgen-stage \
 && strip /tmp/tpcgen-stage/bin/tpcgen-cli \
 && /tmp/tpcgen-stage/bin/tpcgen-cli --version

# ==============================================================================
# Stage 2b (optional): Fetch pg_duckdb release (pruned when WITH_PG_DUCKDB=0)
# ==============================================================================
FROM ubuntu:${UBUNTU_VERSION} AS pgduckdb-downloader

ARG PG_MAJOR
ARG PG_DUCKDB_VERSION
ARG TARGETARCH

ENV DEBIAN_FRONTEND=noninteractive

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
    && ARCH="${TARGETARCH:-$(dpkg --print-architecture)}" \
    && case "$ARCH" in \
         amd64) PG_DUCKDB_ARCH="x86_64" ;; \
         arm64) PG_DUCKDB_ARCH="aarch64" ;; \
         *) echo "Unsupported architecture for pg_duckdb: $ARCH" >&2; exit 1 ;; \
       esac \
    && PKG_DIR="pg_duckdb-pg${PG_MAJOR}-linux-${PG_DUCKDB_ARCH}" \
    && if [ "${PG_DUCKDB_VERSION}" = "latest" ]; then \
         PG_DUCKDB_URL="https://github.com/duckdb/pg_duckdb/releases/latest/download/${PKG_DIR}.tar.gz"; \
       else \
         PG_DUCKDB_URL="https://github.com/duckdb/pg_duckdb/releases/download/${PG_DUCKDB_VERSION}/${PKG_DIR}.tar.gz"; \
       fi \
    && curl -fsSL "$PG_DUCKDB_URL" -o /tmp/pg_duckdb.tar.gz \
    && mkdir -p /tmp/pgduckdb-stage/lib /tmp/pgduckdb-stage/extension \
    && tar -xzf /tmp/pg_duckdb.tar.gz -C /tmp \
    && install -m 0755 "/tmp/${PKG_DIR}/lib/pg_duckdb.so" /tmp/pgduckdb-stage/lib/pg_duckdb.so \
    && cp -a "/tmp/${PKG_DIR}/extension/." /tmp/pgduckdb-stage/extension/ \
    && rm -rf /tmp/pg_duckdb.tar.gz "/tmp/${PKG_DIR}" /var/lib/apt/lists/*

# ==============================================================================
# Stage 3: Pure PG + pg_yaap runtime target (`docker build --target runtime`)
# ==============================================================================
FROM ubuntu:${UBUNTU_VERSION} AS runtime

ARG PG_MAJOR
ARG YAAP_VERSION=""

ENV DEBIAN_FRONTEND=noninteractive \
    PG_MAJOR="${PG_MAJOR}" \
    PGDATA="/var/lib/postgresql/data" \
    POSTGRES_USER="postgres" \
    POSTGRES_DB="postgres" \
    PATH="/usr/lib/postgresql/${PG_MAJOR}/bin:${PATH}"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

COPY --from=builder /tmp/yaap-stage /tmp/yaap-stage

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      gnupg \
      gosu \
      lsb-release \
      locales \
      postgresql-common \
    && sed -i -E 's/^#?[[:space:]]*create_main_cluster[[:space:]]*=.*/create_main_cluster = false/' /etc/postgresql-common/createcluster.conf \
    && install -d /usr/share/postgresql-common/pgdg \
    && curl -fsSL -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc \
         https://www.postgresql.org/media/keys/ACCC4CF8.asc \
    && echo "deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt noble-pgdg main" \
         > /etc/apt/sources.list.d/pgdg.list \
    && apt-get update \
    && mapfile -t RUNTIME_DEPS < /tmp/yaap-stage/runtime-apt-deps.txt \
    && apt-get install -y --no-install-recommends \
         "postgresql-${PG_MAJOR}" \
         "postgresql-${PG_MAJOR}-jit" \
         ${RUNTIME_DEPS[@]+"${RUNTIME_DEPS[@]}"} \
    && locale-gen en_US.UTF-8 C.UTF-8 \
    && cp -a /tmp/yaap-stage/usr/. /usr/ \
    && rm -rf /tmp/yaap-stage \
    && test -f "/usr/lib/postgresql/${PG_MAJOR}/lib/llvmjit.so" \
    && ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_yaap.so" \
    && if ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_yaap.so" | grep -qi "libLLVM"; then \
         echo "pg_yaap.so must remain free of libLLVM dependencies!" >&2; \
         exit 1; \
       fi \
    && if [ -f "/usr/lib/postgresql/${PG_MAJOR}/lib/yaap_llvmjit.so" ]; then \
         ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/yaap_llvmjit.so"; \
         if ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/yaap_llvmjit.so" | grep -q "not found"; then \
           echo "Missing runtime shared library for yaap_llvmjit.so!" >&2; \
           exit 1; \
         fi; \
       fi \
    && ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/llvmjit.so" \
    && if ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_yaap.so" | grep -q "not found"; then \
         echo "Missing runtime shared library for pg_yaap.so!" >&2; \
         exit 1; \
       fi \
    && rm -rf /var/lib/apt/lists/*

COPY docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY docker/common/write_pg_conf.sh /opt/pg_yaap/bin/write_pg_conf.sh

RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh /opt/pg_yaap/bin/write_pg_conf.sh \
    && mkdir -p /var/run/postgresql "$PGDATA" \
    && chown -R postgres:postgres /var/run/postgresql /var/lib/postgresql

EXPOSE 5432

LABEL org.opencontainers.image.title="pg_yaap" \
      org.opencontainers.image.version="${YAAP_VERSION}" \
      org.opencontainers.image.description="PostgreSQL ${PG_MAJOR} with pg_yaap analytical execution engine on Ubuntu 24.04" \
      org.opencontainers.image.source="https://github.com/yuuch/pg_yaap" \
      org.opencontainers.image.licenses="Apache-2.0"

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["postgres"]

# ==============================================================================
# Stage 4a (optional): TPC-H tooling (`WITH_TPCH=1`)
# ==============================================================================
FROM runtime AS tpch-0

FROM runtime AS tpch-1

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV YAAP_TPCH_DIR="/opt/pg_yaap/tpch"

RUN --mount=type=bind,from=tpcgen-builder,source=/tmp/tpcgen-stage/bin/tpcgen-cli,target=/tmp/tpcgen-cli \
    if [ ! -x /usr/local/bin/tpcgen-cli ]; then \
      install -m 0755 /tmp/tpcgen-cli /usr/local/bin/tpcgen-cli; \
      ldd /usr/local/bin/tpcgen-cli; \
      if ldd /usr/local/bin/tpcgen-cli | grep -q "not found"; then \
        echo "Missing runtime shared library for tpcgen-cli!" >&2; \
        exit 1; \
      fi; \
      /usr/local/bin/tpcgen-cli --version; \
    fi; \
    if ! command -v python3 >/dev/null 2>&1; then \
      apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*; \
    fi

COPY docker/tpch /opt/pg_yaap/tpch

RUN chmod 0755 \
      /opt/pg_yaap/tpch/gen_load_tpch.sh \
      /opt/pg_yaap/tpch/run_tpch.sh \
    && ln -sfn /opt/pg_yaap/bin/write_pg_conf.sh /opt/pg_yaap/tpch/write_pg_conf.sh \
    && ln -sfn /opt/pg_yaap/tpch/gen_load_tpch.sh /usr/local/bin/pg_yaap_load_tpch \
    && ln -sfn /opt/pg_yaap/tpch/run_tpch.sh /usr/local/bin/pg_yaap_tpch

FROM tpch-${WITH_TPCH} AS with-tpch

# ==============================================================================
# Stage 4b (optional): TPC-DS tooling (`WITH_TPCDS=1`)
# ==============================================================================
FROM with-tpch AS tpcds-0

FROM with-tpch AS tpcds-1

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV YAAP_TPCDS_DIR="/opt/pg_yaap/tpcds"

RUN --mount=type=bind,from=tpcgen-builder,source=/tmp/tpcgen-stage/bin/tpcgen-cli,target=/tmp/tpcgen-cli \
    if [ ! -x /usr/local/bin/tpcgen-cli ]; then \
      install -m 0755 /tmp/tpcgen-cli /usr/local/bin/tpcgen-cli; \
      ldd /usr/local/bin/tpcgen-cli; \
      if ldd /usr/local/bin/tpcgen-cli | grep -q "not found"; then \
        echo "Missing runtime shared library for tpcgen-cli!" >&2; \
        exit 1; \
      fi; \
      /usr/local/bin/tpcgen-cli --version; \
    fi; \
    if ! command -v python3 >/dev/null 2>&1; then \
      apt-get update && apt-get install -y --no-install-recommends python3 && rm -rf /var/lib/apt/lists/*; \
    fi

COPY docker/tpcds /opt/pg_yaap/tpcds

RUN chmod 0755 \
      /opt/pg_yaap/tpcds/gen_load_tpcds.sh \
      /opt/pg_yaap/tpcds/run_tpcds.sh \
    && ln -sfn /opt/pg_yaap/tpcds/gen_load_tpcds.sh /usr/local/bin/pg_yaap_load_tpcds \
    && ln -sfn /opt/pg_yaap/tpcds/run_tpcds.sh /usr/local/bin/pg_yaap_tpcds

FROM tpcds-${WITH_TPCDS} AS with-tpcds

# ==============================================================================
# Stage 4c (optional): pg_duckdb extension (`WITH_PG_DUCKDB=1`)
# ==============================================================================
FROM with-tpcds AS pgduckdb-0

FROM with-tpcds AS pgduckdb-1

ARG PG_MAJOR

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

COPY --from=pgduckdb-downloader /tmp/pgduckdb-stage/lib/pg_duckdb.so "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_duckdb.so"
COPY --from=pgduckdb-downloader /tmp/pgduckdb-stage/extension/ "/usr/share/postgresql/${PG_MAJOR}/extension/"

RUN ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_duckdb.so" \
 && if ldd "/usr/lib/postgresql/${PG_MAJOR}/lib/pg_duckdb.so" | grep -q "not found"; then \
      echo "Missing runtime shared library for pg_duckdb.so!" >&2; \
      exit 1; \
    fi

FROM pgduckdb-${WITH_PG_DUCKDB} AS final

ARG WITH_TPCH
ARG WITH_TPCDS
ARG WITH_PG_DUCKDB

LABEL org.pg_yaap.with_tpch="${WITH_TPCH}" \
      org.pg_yaap.with_tpcds="${WITH_TPCDS}" \
      org.pg_yaap.with_pg_duckdb="${WITH_PG_DUCKDB}"
