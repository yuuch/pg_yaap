#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/package_ubuntu_release.sh \
  --version VERSION \
  --arch amd64|arm64 \
  [--pg-major 19] \
  [--build-dir build] \
  [--output-dir dist] \
  [--pg-config /usr/lib/postgresql/19/bin/pg_config]

Packages a compiled pg_yaap release for Ubuntu 24.04 into:
  1. postgresql-<pg_major>-pg-yaap_<version>_ubuntu24.04_<arch>.deb (core extension + yaap_llvmjit provider)
  2. pg_yaap-<version>-pg<pg_major>-ubuntu24.04-<arch>.tar.gz
EOF
}

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/.." && pwd)

version=""
arch=""
pg_major="19"
build_dir="$repo_root/build"
output_dir="$repo_root/dist"
pg_config_bin=""

while (($#)); do
  case "$1" in
    --version)
      (($# >= 2)) || { usage >&2; exit 2; }
      version=$2
      shift 2
      ;;
    --arch)
      (($# >= 2)) || { usage >&2; exit 2; }
      arch=$2
      shift 2
      ;;
    --pg-major)
      (($# >= 2)) || { usage >&2; exit 2; }
      pg_major=$2
      shift 2
      ;;
    --build-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      build_dir=$2
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      output_dir=$2
      shift 2
      ;;
    --pg-config)
      (($# >= 2)) || { usage >&2; exit 2; }
      pg_config_bin=$2
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[[ -n "$version" ]] || { echo "--version is required" >&2; usage >&2; exit 2; }
[[ -n "$arch" ]] || { echo "--arch is required" >&2; usage >&2; exit 2; }

version="${version#v}"
if [[ -z "$pg_config_bin" ]]; then
  pg_config_bin="/usr/lib/postgresql/${pg_major}/bin/pg_config"
fi

so_path="${build_dir}/pg_yaap.so"
if [[ ! -f "$so_path" ]]; then
  echo "Missing compiled module: $so_path" >&2
  exit 1
fi
jit_so_path="${build_dir}/yaap_llvmjit.so"
if [[ ! -f "$jit_so_path" ]]; then
  echo "Missing compiled JIT provider module: $jit_so_path" >&2
  exit 1
fi

pg_pkglibdir=$("$pg_config_bin" --pkglibdir)
pg_sharedir=$("$pg_config_bin" --sharedir)

mkdir -p "$output_dir"
work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT

staged_so="${work_dir}/pg_yaap.so"
cp "$so_path" "$staged_so"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$staged_so"
fi

if ldd "$staged_so" | grep -qi "libLLVM"; then
  echo "pg_yaap.so must remain free of direct libLLVM dependencies!" >&2
  ldd "$staged_so" >&2
  exit 1
fi

staged_jit_so="${work_dir}/yaap_llvmjit.so"
cp "$jit_so_path" "$staged_jit_so"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$staged_jit_so"
fi

# Discover runtime Debian package dependencies from ldd (e.g., libllvm*, libstdc++6).
resolve_pkg_for_lib() {
  local lib_path=$1
  local real_path
  real_path=$(readlink -f "$lib_path" 2>/dev/null || echo "$lib_path")
  local candidate pkg
  for candidate in \
    "$lib_path" \
    "$real_path" \
    "/usr${lib_path}" \
    "${lib_path#/usr}" \
    "/usr${real_path}" \
    "${real_path#/usr}"
  do
    if pkg=$(dpkg -S "$candidate" 2>/dev/null | head -n1 | cut -d: -f1); then
      if [[ -n "$pkg" ]]; then
        echo "$pkg"
        return 0
      fi
    fi
  done
  return 1
}

collect_ldd_deps() {
  local base_dep=$1
  shift
  local -A dep_set=()
  dep_set["$base_dep"]=1

  local binary_path
  for binary_path in "$@"; do
    while IFS= read -r line; do
      if [[ "$line" =~ "not found" ]]; then
        echo "Unresolved shared library dependency in ${binary_path}: $line" >&2
        return 1
      fi
      if [[ "$line" =~ "=>"[[:space:]]+(/[^[:space:]]+) ]]; then
        local lib_path="${BASH_REMATCH[1]}"
        local pkg
        if pkg=$(resolve_pkg_for_lib "$lib_path"); then
          dep_set["$pkg"]=1
        fi
      fi
    done < <(ldd "$binary_path")
  done

  local deps=("$base_dep")
  local pkg
  while IFS= read -r pkg; do
    if [[ -n "$pkg" && "$pkg" != "$base_dep" ]]; then
      deps+=("$pkg")
    fi
  done < <(printf '%s\n' "${!dep_set[@]}" | sort)

  local out="${deps[0]}"
  local i
  for ((i = 1; i < ${#deps[@]}; i++)); do
    out+=", ${deps[i]}"
  done
  echo "$out"
}

pkg_depends_csv=$(collect_ldd_deps "postgresql-${pg_major}" "$staged_so" "$staged_jit_so")

# 1. Build unified Debian package (.deb) — core extension + yaap_llvmjit provider
pkg_name="postgresql-${pg_major}-pg-yaap"
deb_version="${version//-/\~}-1~ubuntu24.04"
deb_root="${work_dir}/deb-root"
deb_file="${output_dir}/${pkg_name}_${version}_ubuntu24.04_${arch}.deb"

install -d -m 0755 \
  "${deb_root}/DEBIAN" \
  "${deb_root}${pg_pkglibdir}" \
  "${deb_root}${pg_sharedir}/extension" \
  "${deb_root}/usr/share/doc/${pkg_name}"

install -m 0644 "$staged_so" "${deb_root}${pg_pkglibdir}/pg_yaap.so"
install -m 0644 "$staged_jit_so" "${deb_root}${pg_pkglibdir}/yaap_llvmjit.so"
install -m 0644 "${repo_root}/pg_yaap.control" "${deb_root}${pg_sharedir}/extension/pg_yaap.control"
install -m 0644 "${repo_root}/pg_yaap--1.0.sql" "${deb_root}${pg_sharedir}/extension/pg_yaap--1.0.sql"
install -m 0644 "${repo_root}/README.md" "${deb_root}/usr/share/doc/${pkg_name}/README.md"
install -m 0644 "${repo_root}/LICENSE" "${deb_root}/usr/share/doc/${pkg_name}/LICENSE"

installed_size_kb=$(du -sk "$deb_root" | awk '{print $1}')

cat > "${deb_root}/DEBIAN/control" <<EOF
Package: ${pkg_name}
Version: ${deb_version}
Section: database
Priority: optional
Architecture: ${arch}
Maintainer: pg_yaap Maintainers <ywchcs@gmail.com>
Homepage: https://github.com/yuuch/pg_yaap
Installed-Size: ${installed_size_kb}
Depends: ${pkg_depends_csv}
Description: Parallel vectorized analytical engine extension for PostgreSQL ${pg_major}
 pg_yaap intercepts analytical SELECT queries in PostgreSQL and executes them
 through a DuckDB-inspired C++ optimizer and parallel vectorized pipeline
 execution engine with built-in LLVM OrcJIT deform acceleration
 (yaap_llvmjit.so).
EOF

dpkg-deb --root-owner-group --build "$deb_root" "$deb_file"

# 2. Build portable tarball (.tar.gz)
tar_stem="pg_yaap-${version}-pg${pg_major}-ubuntu24.04-${arch}"
tar_root="${work_dir}/${tar_stem}"
tar_file="${output_dir}/${tar_stem}.tar.gz"

install -d -m 0755 \
  "${tar_root}/lib" \
  "${tar_root}/share/extension"

install -m 0644 "$staged_so" "${tar_root}/lib/pg_yaap.so"
install -m 0644 "$staged_jit_so" "${tar_root}/lib/yaap_llvmjit.so"
install -m 0644 "${repo_root}/pg_yaap.control" "${tar_root}/share/extension/pg_yaap.control"
install -m 0644 "${repo_root}/pg_yaap--1.0.sql" "${tar_root}/share/extension/pg_yaap--1.0.sql"
install -m 0644 "${repo_root}/README.md" "${tar_root}/README.md"
install -m 0644 "${repo_root}/LICENSE" "${tar_root}/LICENSE"

cat > "${tar_root}/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
pg_config_bin=${PG_CONFIG:-pg_config}

if [[ "${1:-}" == "--pg-config" ]]; then
  pg_config_bin=${2:?--pg-config requires a path}
fi

command -v "$pg_config_bin" >/dev/null || {
  echo "Cannot find pg_config: $pg_config_bin (set PG_CONFIG or pass --pg-config)" >&2
  exit 1
}

pkglibdir=$("$pg_config_bin" --pkglibdir)
sharedir=$("$pg_config_bin" --sharedir)

install_cmd=(install)
if [[ ! -w "$pkglibdir" || ! -w "${sharedir}/extension" ]]; then
  install_cmd=(sudo install)
fi

"${install_cmd[@]}" -d -m 0755 "$pkglibdir" "${sharedir}/extension"
"${install_cmd[@]}" -m 0644 "${script_dir}/lib/pg_yaap.so" "${pkglibdir}/pg_yaap.so"
"${install_cmd[@]}" -m 0644 "${script_dir}/lib/yaap_llvmjit.so" "${pkglibdir}/yaap_llvmjit.so"
"${install_cmd[@]}" -m 0644 "${script_dir}/share/extension/pg_yaap.control" "${sharedir}/extension/pg_yaap.control"
"${install_cmd[@]}" -m 0644 "${script_dir}/share/extension/pg_yaap--1.0.sql" "${sharedir}/extension/pg_yaap--1.0.sql"

echo "Installed pg_yaap into ${pkglibdir} and ${sharedir}/extension"
echo "Verify with: psql -d postgres -c \"LOAD 'pg_yaap'; SHOW pg_yaap.enabled; SELECT yaap_jit_available();\""
EOF
chmod 0755 "${tar_root}/install.sh"

tar -C "$work_dir" -czf "$tar_file" "$tar_stem"

echo "Created packages:"
ls -lh "$deb_file" "$tar_file"
echo "Debian Depends: ${pkg_depends_csv}"
