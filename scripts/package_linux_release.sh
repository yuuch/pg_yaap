#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/package_linux_release.sh \
  --version VERSION \
  --arch x86_64|aarch64 \
  [--pg-major 19] \
  [--build-dir build] \
  [--output-dir dist] \
  [--pg-config /usr/pgsql-19/bin/pg_config] \
  [--max-glibc 2.28] \
  [--max-glibcxx 3.4.25] \
  [--max-cxxabi 1.3.11] \
  [--expect-static-llvm]

Packages a compiled portable Linux pg_yaap release into:
  pg_yaap-<version>-pg<pg_major>-linux-<arch>.tar.gz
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
max_glibc=""
max_glibcxx=""
max_cxxabi=""
expect_static_llvm="false"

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
    --max-glibc)
      (($# >= 2)) || { usage >&2; exit 2; }
      max_glibc=$2
      shift 2
      ;;
    --max-glibcxx)
      (($# >= 2)) || { usage >&2; exit 2; }
      max_glibcxx=$2
      shift 2
      ;;
    --max-cxxabi)
      (($# >= 2)) || { usage >&2; exit 2; }
      max_cxxabi=$2
      shift 2
      ;;
    --expect-static-llvm)
      expect_static_llvm="true"
      shift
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
case "$arch" in
  x86_64|aarch64) ;;
  *) echo "Unsupported --arch: ${arch} (expected x86_64 or aarch64)" >&2; exit 2 ;;
esac

version="${version#v}"
if [[ -z "$pg_config_bin" ]]; then
  pg_config_bin="/usr/pgsql-${pg_major}/bin/pg_config"
fi
command -v "$pg_config_bin" >/dev/null || {
  echo "Cannot find pg_config: $pg_config_bin" >&2
  exit 1
}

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

mkdir -p "$output_dir"
work_dir=$(mktemp -d)
trap 'rm -rf "$work_dir"' EXIT

staged_so="${work_dir}/pg_yaap.so"
cp "$so_path" "$staged_so"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$staged_so"
fi

staged_jit_so="${work_dir}/yaap_llvmjit.so"
cp "$jit_so_path" "$staged_jit_so"
if command -v strip >/dev/null 2>&1; then
  strip --strip-unneeded "$staged_jit_so"
fi

check_binary_deps() {
  local bin=$1
  local label=$2
  echo "=== ldd ${label} ==="
  ldd "$bin"
  if ldd "$bin" | grep -q "not found"; then
    echo "Found unresolved shared libraries in ${label}!" >&2
    exit 1
  fi
  if command -v objdump >/dev/null 2>&1; then
    local highest_glibc highest_glibcxx highest_cxxabi
    highest_glibc=$(objdump -T "$bin" | grep -oE 'GLIBC_[0-9.]+' | sort -uV | tail -n1 || true)
    highest_glibcxx=$(objdump -T "$bin" | grep -oE 'GLIBCXX_[0-9.]+' | sort -uV | tail -n1 || true)
    highest_cxxabi=$(objdump -T "$bin" | grep -oE 'CXXABI_[0-9.]+' | sort -uV | tail -n1 || true)
    echo "${label} highest GLIBC:   ${highest_glibc:-none}"
    echo "${label} highest GLIBCXX: ${highest_glibcxx:-none}"
    echo "${label} highest CXXABI:  ${highest_cxxabi:-none}"
    check_max_symver() {
      local sym_prefix=$1
      local max_ver=$2
      local highest_sym=$3
      if [[ -n "$max_ver" && -n "$highest_sym" ]]; then
        local found_ver="${highest_sym#${sym_prefix}_}"
        local top_ver
        top_ver=$(printf '%s\n%s\n' "$max_ver" "$found_ver" | sort -V | tail -n1)
        if [[ "$top_ver" != "$max_ver" ]]; then
          echo "${label} requires ${highest_sym}, exceeding baseline ${sym_prefix}_${max_ver}!" >&2
          exit 1
        fi
      fi
    }
    check_max_symver "GLIBC" "$max_glibc" "$highest_glibc"
    check_max_symver "GLIBCXX" "$max_glibcxx" "$highest_glibcxx"
    check_max_symver "CXXABI" "$max_cxxabi" "$highest_cxxabi"
  fi
}

check_binary_deps "$staged_so" "pg_yaap.so"
if ldd "$staged_so" | grep -qi "libLLVM"; then
  echo "pg_yaap.so must remain free of direct libLLVM dependencies!" >&2
  exit 1
fi

check_binary_deps "$staged_jit_so" "yaap_llvmjit.so"
if [[ "$expect_static_llvm" == "true" ]] && ldd "$staged_jit_so" | grep -qi "libLLVM"; then
  echo "yaap_llvmjit.so unexpectedly depends on dynamic libLLVM!" >&2
  exit 1
fi

control_file="${build_dir}/pg_yaap.control"
if [[ ! -f "$control_file" ]]; then
  echo "Missing generated extension control file: $control_file" >&2
  exit 1
fi
sql_filename="pg_yaap--${version}.sql"
sql_file="${build_dir}/${sql_filename}"
if [[ ! -f "$sql_file" ]]; then
  echo "Missing generated extension SQL file: $sql_file (ensure meson was configured with -Dyaap_version=${version})" >&2
  exit 1
fi

tar_stem="pg_yaap-${version}-pg${pg_major}-linux-${arch}"
tar_root="${work_dir}/${tar_stem}"
tar_file="${output_dir}/${tar_stem}.tar.gz"

install -d -m 0755 \
  "${tar_root}/lib" \
  "${tar_root}/share/extension"

install -m 0644 "$staged_so" "${tar_root}/lib/pg_yaap.so"
install -m 0644 "$staged_jit_so" "${tar_root}/lib/yaap_llvmjit.so"
install -m 0644 "$control_file" "${tar_root}/share/extension/pg_yaap.control"
install -m 0644 "$sql_file" "${tar_root}/share/extension/${sql_filename}"
install -m 0644 "${repo_root}/README.md" "${tar_root}/README.md"
install -m 0644 "${repo_root}/LICENSE" "${tar_root}/LICENSE"

cat > "${tar_root}/install.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail

script_dir=\$(cd -- "\$(dirname -- "\${BASH_SOURCE[0]}")" && pwd)
pg_config_bin=\${PG_CONFIG:-pg_config}

if [[ "\${1:-}" == "--pg-config" ]]; then
  pg_config_bin=\${2:?--pg-config requires a path}
fi

command -v "\$pg_config_bin" >/dev/null || {
  echo "Cannot find pg_config: \$pg_config_bin (set PG_CONFIG or pass --pg-config)" >&2
  exit 1
}

pkglibdir=\$("\$pg_config_bin" --pkglibdir)
sharedir=\$("\$pg_config_bin" --sharedir)

install_cmd=(install)
if [[ ! -w "\$pkglibdir" || ! -w "\${sharedir}/extension" ]]; then
  install_cmd=(sudo install)
fi

"\${install_cmd[@]}" -d -m 0755 "\$pkglibdir" "\${sharedir}/extension"
"\${install_cmd[@]}" -m 0644 "\${script_dir}/lib/pg_yaap.so" "\${pkglibdir}/pg_yaap.so"
"\${install_cmd[@]}" -m 0644 "\${script_dir}/lib/yaap_llvmjit.so" "\${pkglibdir}/yaap_llvmjit.so"
"\${install_cmd[@]}" -m 0644 "\${script_dir}/share/extension/pg_yaap.control" "\${sharedir}/extension/pg_yaap.control"
"\${install_cmd[@]}" -m 0644 "\${script_dir}/share/extension/${sql_filename}" "\${sharedir}/extension/${sql_filename}"

echo "Installed pg_yaap into \${pkglibdir} and \${sharedir}/extension"
echo "Verify with: psql -d postgres -c \"LOAD 'pg_yaap'; SHOW pg_yaap.enabled; SELECT yaap_jit_available();\""
EOF
chmod 0755 "${tar_root}/install.sh"

tar -C "$work_dir" -czf "$tar_file" "$tar_stem"

echo "Created portable Linux package:"
ls -lh "$tar_file"
