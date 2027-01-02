project(
  'pg_yaap',
  ['c', 'cpp'],
  version: '0.0.0-dev',
  default_options: [
    'cpp_std=c++20',
    'warning_level=2',
    'werror=true',
    'b_ndebug=if-release',
  ],
)

fs = import('fs')
cc = meson.get_compiler('c')
cxx = meson.get_compiler('cpp')

standalone_no_pg = get_option('standalone_no_pg')

pg_includedir_server = ''
pg_pkglibdir = ''
pg_sharedir = ''
pg_bindir = ''
pg_cppflags = []
pg_cflags = []
pg_cflags_sl = []
pg_ldflags = []
pg_ldflags_sl = []
pg_libs = []
pg_has_llvm = false
pg_has_icu = false
pg_has_visibility_attr = true
pg_has_so_dlsuffix = false
pg_mod_name_suffix = []
pg_icu_dep = []
pg_icu_inc_args = []

if not standalone_no_pg
  pg_config = find_program(get_option('pg_config'), required: true)
  grep = find_program('grep', required: true)

  pg_includedir_server = run_command(pg_config, '--includedir-server', check: true).stdout().strip()
  pg_pkglibdir = run_command(pg_config, '--pkglibdir', check: true).stdout().strip()
  pg_sharedir = run_command(pg_config, '--sharedir', check: true).stdout().strip()
  pg_bindir = run_command(pg_config, '--bindir', check: true).stdout().strip()

  pg_cppflags_raw = run_command(pg_config, '--cppflags', check: true).stdout().strip()
  if pg_cppflags_raw != ''
    pg_cppflags = pg_cppflags_raw.split()
  endif

  pg_cflags_raw = run_command(pg_config, '--cflags', check: true).stdout().strip()
  if pg_cflags_raw != ''
    pg_cflags = pg_cflags_raw.split()
  endif

  pg_cflags_sl_raw = run_command(pg_config, '--cflags_sl', check: true).stdout().strip()
  if pg_cflags_sl_raw != ''
    pg_cflags_sl = pg_cflags_sl_raw.split()
  endif

  pg_ldflags_raw = run_command(pg_config, '--ldflags', check: true).stdout().strip()
  if pg_ldflags_raw != ''
    pg_ldflags = pg_ldflags_raw.split()
  endif

  pg_ldflags_sl_raw = run_command(pg_config, '--ldflags_sl', check: true).stdout().strip()
  if pg_ldflags_sl_raw != ''
    pg_ldflags_sl = pg_ldflags_sl_raw.split()
  endif

  pg_libs_raw = run_command(pg_config, '--libs', check: true).stdout().strip()
  if pg_libs_raw != ''
    pg_libs = pg_libs_raw.split()
  endif

  pg_config_header = join_paths(pg_includedir_server, 'pg_config.h')
  if not fs.exists(pg_config_header)
    error('Could not find pg_config.h under ' + pg_includedir_server)
  endif

  pg_has_llvm = run_command(grep, '-q', 'USE_LLVM 1', pg_config_header, check: false).returncode() == 0
  pg_has_icu = run_command(grep, '-q', 'USE_ICU 1', pg_config_header, check: false).returncode() == 0
  pg_has_visibility_attr = run_command(grep, '-q', 'HAVE_VISIBILITY_ATTRIBUTE 1', pg_config_header, check: false).returncode() == 0
  pg_has_so_dlsuffix = run_command(grep, '-q', '#define DLSUFFIX "\\.so"', pg_config_header, check: false).returncode() == 0
  pg_mod_name_suffix = pg_has_so_dlsuffix ? 'so' : []
  if pg_has_icu
    icu_uc = dependency('icu-uc', required: false)
    if icu_uc.found()
      pg_icu_dep = [icu_uc.partial_dependency(compile_args: true, includes: true)]
    elif host_machine.system() == 'darwin'
      foreach icu_inc : ['/opt/homebrew/opt/icu4c/include', '/usr/local/opt/icu4c/include']
        if fs.is_file(join_paths(icu_inc, 'unicode', 'ucol.h'))
          pg_icu_inc_args = ['-isystem', icu_inc]
          break
        endif
      endforeach
      if pg_icu_inc_args.length() == 0
        brew = find_program('brew', required: false)
        if brew.found()
          icu_prefix_res = run_command(brew, '--prefix', 'icu4c', check: false)
          if icu_prefix_res.returncode() == 0
            brew_icu_inc = join_paths(icu_prefix_res.stdout().strip(), 'include')
            if fs.is_file(join_paths(brew_icu_inc, 'unicode', 'ucol.h'))
              pg_icu_inc_args = ['-isystem', brew_icu_inc]
            endif
          endif
        endif
      endif
    endif
  endif
endif

llvm_cppflags = []
llvm_ldflags = []
llvm_libs = []

llvm_config_opt = get_option('llvm_config')
if llvm_config_opt == ''
  llvm_config = find_program(
    ['llvm-config', 'llvm-config-22', 'llvm-config-21', 'llvm-config-20', 'llvm-config-19', 'llvm-config-18'],
    required: not standalone_no_pg,
  )
else
  llvm_config = find_program(llvm_config_opt, required: true)
endif

if llvm_config.found()
  llvm_cppflags_raw = run_command(llvm_config, '--cflags', check: true).stdout().strip()
  if llvm_cppflags_raw != ''
    llvm_cppflags = llvm_cppflags_raw.split()
  endif

  llvm_ldflags_raw = run_command(llvm_config, '--ldflags', check: true).stdout().strip()
  if llvm_ldflags_raw != ''
    llvm_ldflags = llvm_ldflags_raw.split()
  endif

  llvm_link_mode_args = get_option('llvm_link_static') ? ['--link-static'] : []
  llvm_libs_raw = run_command(llvm_config, llvm_link_mode_args + ['--libs', '--system-libs', 'core', 'analysis', 'orcjit', 'native'], check: true).stdout().strip()
  if llvm_libs_raw != ''
    llvm_libs = llvm_libs_raw.split()
  endif
endif

yaap_version_opt = get_option('yaap_version').strip()
yaap_version = yaap_version_opt != '' ? yaap_version_opt : meson.project_version()
if yaap_version == '' or yaap_version.contains('--') or yaap_version.contains('/') or yaap_version.contains('\\') or yaap_version.contains('\'') or yaap_version.contains(' ') or yaap_version.contains('\t')
  error('Invalid yaap_version for PostgreSQL extension version: ' + yaap_version)
endif

message('pg_yaap version: ' + yaap_version)
if standalone_no_pg
  message('Standalone PG-free build mode (-Dstandalone_no_pg=true): skipping pg_config and PostgreSQL host targets')
  if llvm_config.found()
    message('Using llvm-config: ' + llvm_config.full_path() + ' (static=' + (get_option('llvm_link_static') ? 'yes' : 'no') + ')')
  else
    message('llvm-config not found: skipping optional yaap_llvmjit target in standalone_no_pg mode')
  endif
else
  yaap_version_conf = configuration_data()
  yaap_version_conf.set_quoted('PG_YAAP_VERSION', yaap_version)
  yaap_control_conf = configuration_data()
  yaap_control_conf.set('PG_YAAP_VERSION_RAW', yaap_version)
  pg_yaap_version_h = configure_file(
    output: 'pg_yaap_version.h',
    configuration: yaap_version_conf,
  )
  yaap_sql_filename = 'pg_yaap--@0@.sql'.format(yaap_version)
  configure_file(
    input: 'pg_yaap.control.in',
    output: 'pg_yaap.control',
    configuration: yaap_control_conf,
    install: true,
    install_dir: join_paths(pg_sharedir, 'extension'),
  )
  configure_file(
    input: 'pg_yaap.sql',
    output: yaap_sql_filename,
    copy: true,
    install: true,
    install_dir: join_paths(pg_sharedir, 'extension'),
  )

  message('PostgreSQL extension SQL: ' + yaap_sql_filename)
  message('Using pg_config: ' + pg_config.full_path())
  message('Using llvm-config: ' + llvm_config.full_path() + ' (static=' + (get_option('llvm_link_static') ? 'yes' : 'no') + ')')
  message('PostgreSQL include dir: ' + pg_includedir_server)
  message('PostgreSQL module install dir: ' + pg_pkglibdir)
  message('PostgreSQL shared dir: ' + pg_sharedir)
  message('PostgreSQL binary dir: ' + pg_bindir)
  message('PostgreSQL built with LLVM: ' + (pg_has_llvm ? 'yes' : 'no'))
endif

pg_yaap_sources = []
pg_yaap_hot_sources = []

pg_yaap_march = get_option('march')
pg_yaap_sanitize = get_option('b_sanitize')
# GCC 12/13 with -O2 and -fsanitize=address emits false-positive -Warray-bounds
# and -Wstringop-overread inside libstdc++ <bits/stl_algobase.h>
# (__builtin_memmove on 1-element std::initializer_list constructions).
# Suppress only for GCC sanitizer builds so regular GCC builds keep full
# -Werror=array-bounds and -Werror=stringop-overread coverage.
if pg_yaap_sanitize != 'none' and cxx.get_id() == 'gcc'
  add_project_arguments('-Wno-array-bounds', '-Wno-stringop-overread', language: 'cpp')
endif
pg_yaap_optimize_args = []
pg_yaap_hot_optimize_args = []
if get_option('optimization') in ['2', '3'] and pg_yaap_sanitize == 'none'
  pg_yaap_optimize_args += ['-O2']
endif
if get_option('optimization') in ['2', '3', 's'] and pg_yaap_sanitize == 'none'
  pg_yaap_hot_optimize_args += [
    '-O3',
    '-ftree-vectorize',
    '-funroll-loops',
    '-fno-math-errno',
  ]
endif
if pg_yaap_march != ''
  pg_yaap_optimize_args += ['-march=' + pg_yaap_march]
  pg_yaap_hot_optimize_args += ['-march=' + pg_yaap_march]
endif

pg_yaap_inc = include_directories(
  'src',
  'src/executor',
  'src/optimizer',
  'src/core',
)

subdir('src')

c_only_pg_flags = [
  '-Wmissing-prototypes',
  '-Wdeclaration-after-statement',
  '-Wmissing-variable-declarations',
  '-Wstrict-prototypes',
  '-Wold-style-definition',
  '-Wnested-externs',
]
two_token_flags = ['-isysroot', '-isystem', '-arch', '-I']

llvm_cppflags_sys = []
pending_llvm_tok = ''
foreach tok : llvm_cppflags
  if pending_llvm_tok != ''
    if pending_llvm_tok == '-I'
      llvm_cppflags_sys += ['-isystem', tok]
    else
      llvm_cppflags_sys += [pending_llvm_tok, tok]
    endif
    pending_llvm_tok = ''
    continue
  endif
  if tok in two_token_flags
    pending_llvm_tok = tok
    continue
  endif
  if tok.startswith('-I') and tok != '-I'
    llvm_cppflags_sys += ['-isystem', tok.substring(2)]
  else
    probe_tok = tok.startswith('-Wno-') ? ('-W' + tok.substring(5)) : tok
    if not (tok in c_only_pg_flags) and cxx.has_argument(probe_tok)
      llvm_cppflags_sys += [tok]
    endif
  endif
endforeach

visibility_args = ['-fvisibility=hidden']
if not standalone_no_pg and not pg_has_visibility_attr
  visibility_args += ['-DPGDLLEXPORT=__attribute__((visibility("default")))']
endif

yaap_executor_compiler = static_library(
  'yaap_executor_compiler',
  yaap_executor_compiler_sources,
  include_directories: pg_yaap_inc,
  cpp_args: yaap_core_cpp_args,
  install: false,
)

yaap_executor_storage_hot = static_library(
  'yaap_executor_storage_hot',
  yaap_executor_storage_hot_sources,
  include_directories: pg_yaap_inc,
  cpp_args: yaap_core_kernel_cpp_args,
  install: false,
)

yaap_executor_storage = static_library(
  'yaap_executor_storage',
  yaap_executor_storage_sources,
  include_directories: pg_yaap_inc,
  link_whole: [yaap_executor_storage_hot],
  cpp_args: yaap_core_cpp_args,
  install: false,
)

yaap_executor_operators_hot = static_library(
  'yaap_executor_operators_hot',
  yaap_executor_operators_hot_sources,
  include_directories: pg_yaap_inc,
  cpp_args: yaap_core_kernel_cpp_args,
  install: false,
)

yaap_executor_operators = static_library(
  'yaap_executor_operators',
  yaap_executor_operators_sources,
  include_directories: pg_yaap_inc,
  link_whole: [yaap_executor_operators_hot],
  cpp_args: yaap_core_cpp_args,
  install: false,
)

yaap_executor_runtime = static_library(
  'yaap_executor_runtime',
  yaap_executor_runtime_sources,
  include_directories: pg_yaap_inc,
  cpp_args: yaap_core_cpp_args,
  install: false,
)

if llvm_config.found()
  yaap_llvmjit_cpp_args = ['-fPIC'] + visibility_args + ['-fvisibility-inlines-hidden'] + pg_yaap_optimize_args + llvm_cppflags_sys
  yaap_llvmjit = static_library(
    'yaap_llvmjit',
    yaap_llvmjit_sources,
    include_directories: yaap_llvmjit_inc,
    cpp_args: yaap_llvmjit_cpp_args,
    install: false,
  )
endif

if not standalone_no_pg
  pg_cppflags_sys = []
  pending_cpp_tok = ''
  foreach tok : pg_cppflags
    if pending_cpp_tok != ''
      if pending_cpp_tok == '-I'
        pg_cppflags_sys += ['-isystem', tok]
      else
        pg_cppflags_sys += [pending_cpp_tok, tok]
      endif
      pending_cpp_tok = ''
      continue
    endif
    if tok in two_token_flags
      pending_cpp_tok = tok
      continue
    endif
    if tok.startswith('-I') and tok != '-I'
      pg_cppflags_sys += ['-isystem', tok.substring(2)]
    else
      pg_cppflags_sys += [tok]
    endif
  endforeach

  pg_cflags_c = []
  pg_cflags_cpp = []
  pending_c_tok = ''
  foreach tok : pg_cflags
    if pending_c_tok != ''
      if pending_c_tok == '-I'
        pg_cflags_c += ['-isystem', tok]
        pg_cflags_cpp += ['-isystem', tok]
      else
        pg_cflags_c += [pending_c_tok, tok]
        pg_cflags_cpp += [pending_c_tok, tok]
      endif
      pending_c_tok = ''
      continue
    endif
    if tok in two_token_flags
      pending_c_tok = tok
      continue
    endif
    if tok.startswith('-I') and tok != '-I'
      inc_path = tok.substring(2)
      pg_cflags_c += ['-isystem', inc_path]
      pg_cflags_cpp += ['-isystem', inc_path]
      continue
    endif
    if tok.startswith('-O')
      continue
    endif
    if not get_option('b_lto') and (tok.startswith('-flto') or tok == '-ffat-lto-objects')
      continue
    endif
    probe_tok = tok.startswith('-Wno-') ? ('-W' + tok.substring(5)) : tok
    if cc.has_argument(probe_tok)
      pg_cflags_c += [tok]
    endif
    if not (tok in c_only_pg_flags) and cxx.has_argument(probe_tok)
      pg_cflags_cpp += [tok]
    endif
  endforeach

  pg_sys_inc_args = ['-isystem', pg_includedir_server] + pg_icu_inc_args
  common_cpp_args_no_force_inc = pg_cppflags_sys + pg_cflags_cpp + pg_cflags_sl + visibility_args + ['-fvisibility-inlines-hidden'] + pg_yaap_optimize_args + pg_sys_inc_args
  hot_cpp_args_no_force_inc = pg_cppflags_sys + pg_cflags_cpp + pg_cflags_sl + visibility_args + ['-fvisibility-inlines-hidden'] + pg_yaap_hot_optimize_args + pg_sys_inc_args
  # Keep `-include postgres/compat/pg_yaap_postgres.h` for targets without cpp_pch (e.g. tests)
  common_cpp_args = common_cpp_args_no_force_inc + ['-include', 'postgres/compat/pg_yaap_postgres.h']
  common_c_args = pg_cppflags_sys + pg_cflags_c + pg_cflags_sl + visibility_args + pg_yaap_optimize_args + pg_sys_inc_args

  pg_yaap_link_args = pg_ldflags_sl
  if host_machine.system() == 'darwin'
    pg_yaap_link_args += pg_ldflags + ['-bundle_loader', join_paths(pg_bindir, 'postgres')]
  endif

  yaap_executor_hot = static_library(
    'yaap_executor_hot',
    pg_yaap_hot_sources,
    include_directories: pg_yaap_inc,
    dependencies: pg_icu_dep,
    cpp_args: hot_cpp_args_no_force_inc,
    cpp_pch: 'src/postgres/compat/pg_yaap_pch.hpp',
    install: false,
  )

  pg_yaap_link_args += llvm_ldflags + llvm_libs
  if get_option('llvm_link_static') and host_machine.system() == 'linux'
    pg_yaap_link_args += ['-Wl,--exclude-libs,ALL']
  endif

  pg_yaap = shared_module(
    'pg_yaap',
    pg_yaap_sources + [pg_yaap_version_h],
    include_directories: pg_yaap_inc,
    dependencies: pg_icu_dep,
    link_whole: [yaap_executor_hot],
    link_with: [yaap_executor_runtime, yaap_executor_operators, yaap_executor_compiler, yaap_executor_storage, yaap_optimizer, yaap_core, yaap_llvmjit],
    c_args: common_c_args,
    cpp_args: common_cpp_args_no_force_inc,
    cpp_pch: 'src/postgres/compat/pg_yaap_pch.hpp',
    link_args: pg_yaap_link_args,
    name_prefix: '',
    name_suffix: pg_mod_name_suffix,
    install: true,
    install_dir: pg_pkglibdir,
  )
endif

subdir('tests')
