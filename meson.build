project(
  'pg_yaap',
  ['c', 'cpp'],
  version: '1.0',
  default_options: [
    'cpp_std=c++17',
    'warning_level=1',
  ],
)

fs = import('fs')

pg_config = find_program(get_option('pg_config'), required: true)
grep = find_program('grep', required: true)

pg_includedir_server = run_command(pg_config, '--includedir-server', check: true).stdout().strip()
pg_pkglibdir = run_command(pg_config, '--pkglibdir', check: true).stdout().strip()
pg_sharedir = run_command(pg_config, '--sharedir', check: true).stdout().strip()
pg_bindir = run_command(pg_config, '--bindir', check: true).stdout().strip()

pg_cppflags_raw = run_command(pg_config, '--cppflags', check: true).stdout().strip()
pg_cppflags = []
if pg_cppflags_raw != ''
  pg_cppflags = pg_cppflags_raw.split()
endif

pg_cflags_raw = run_command(pg_config, '--cflags', check: true).stdout().strip()
pg_cflags = []
if pg_cflags_raw != ''
  pg_cflags = pg_cflags_raw.split()
endif

pg_cflags_sl_raw = run_command(pg_config, '--cflags_sl', check: true).stdout().strip()
pg_cflags_sl = []
if pg_cflags_sl_raw != ''
  pg_cflags_sl = pg_cflags_sl_raw.split()
endif

pg_ldflags_raw = run_command(pg_config, '--ldflags', check: true).stdout().strip()
pg_ldflags = []
if pg_ldflags_raw != ''
  pg_ldflags = pg_ldflags_raw.split()
endif

pg_ldflags_sl_raw = run_command(pg_config, '--ldflags_sl', check: true).stdout().strip()
pg_ldflags_sl = []
if pg_ldflags_sl_raw != ''
  pg_ldflags_sl = pg_ldflags_sl_raw.split()
endif

pg_libs_raw = run_command(pg_config, '--libs', check: true).stdout().strip()
pg_libs = []
if pg_libs_raw != ''
  pg_libs = pg_libs_raw.split()
endif

pg_config_header = join_paths(pg_includedir_server, 'pg_config.h')
if not fs.exists(pg_config_header)
  error('Could not find pg_config.h under ' + pg_includedir_server)
endif

pg_has_llvm = run_command(grep, '-q', 'USE_LLVM 1', pg_config_header, check: false).returncode() == 0

jit_opt = get_option('jit')
yaap_jit_enabled = false
llvm_cppflags = []
llvm_ldflags = []
llvm_libs = []

if jit_opt != 'disabled'
  llvm_config_opt = get_option('llvm_config')
  llvm_required = (jit_opt == 'enabled')
  if llvm_config_opt == ''
    llvm_config = find_program(
      ['llvm-config', 'llvm-config-22', 'llvm-config-21', 'llvm-config-20', 'llvm-config-19', 'llvm-config-18'],
      required: llvm_required,
    )
  else
    llvm_config = find_program(llvm_config_opt, required: llvm_required)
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

    llvm_libs_raw = run_command(llvm_config, '--libs', '--system-libs', 'core', 'orcjit', 'native', check: true).stdout().strip()
    if llvm_libs_raw != ''
      llvm_libs = llvm_libs_raw.split()
    endif
    yaap_jit_enabled = true
  endif
endif

message('Using pg_config: ' + pg_config.full_path())
message('PostgreSQL include dir: ' + pg_includedir_server)
message('PostgreSQL module install dir: ' + pg_pkglibdir)
message('PostgreSQL shared dir: ' + pg_sharedir)
message('PostgreSQL binary dir: ' + pg_bindir)
message('PostgreSQL built with LLVM: ' + (pg_has_llvm ? 'yes' : 'no'))
message('Building optional yaap_llvmjit provider: ' + (yaap_jit_enabled ? 'yes' : 'no'))

pg_yaap_sources = []

pg_yaap_march = get_option('march')
pg_yaap_optimize_args = [
  '-O3',
  '-ftree-vectorize',
  '-funroll-loops',
  '-fno-math-errno',
]
if pg_yaap_march != ''
  pg_yaap_optimize_args += ['-march=' + pg_yaap_march]
endif

pg_yaap_inc = include_directories(
  'src',
  'src/core',
  'src/core/optimizer',
  'src/extension',
  'src/executor',
  'src/executor/engine',
)

subdir('src/core')
subdir('src/extension')
subdir('src/executor')
subdir('src/adapter/postgres')

visibility_args = ['-fvisibility=hidden']
common_cpp_args = pg_cppflags + pg_cflags + pg_cflags_sl + visibility_args + ['-fvisibility-inlines-hidden'] + pg_yaap_optimize_args + ['-I' + pg_includedir_server]
# Force-include a header that includes postgres.h and undefines gettext macros
common_cpp_args += ['-include', 'pg_yaap_postgres.h']
common_c_args = pg_cppflags + pg_cflags + pg_cflags_sl + visibility_args + pg_yaap_optimize_args + ['-I' + pg_includedir_server]

pg_yaap_link_args = pg_ldflags_sl
if host_machine.system() == 'darwin'
  pg_yaap_link_args += pg_ldflags + ['-bundle_loader', join_paths(pg_bindir, 'postgres')]
endif

pg_yaap = shared_module(
  'pg_yaap',
  pg_yaap_sources,
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  c_args: common_c_args,
  cpp_args: common_cpp_args,
  link_args: pg_yaap_link_args,
  name_prefix: '',
  install: true,
  install_dir: pg_pkglibdir,
)

if yaap_jit_enabled
  yaap_llvmjit_cpp_args = visibility_args + ['-fvisibility-inlines-hidden'] + pg_yaap_optimize_args + llvm_cppflags
  yaap_llvmjit_link_args = pg_ldflags_sl + llvm_ldflags + llvm_libs
  yaap_llvmjit = shared_module(
    'yaap_llvmjit',
    ['src/executor/engine/yaap_llvmjit.cpp'],
    include_directories: include_directories('src/executor/engine'),
    cpp_args: yaap_llvmjit_cpp_args,
    link_args: yaap_llvmjit_link_args,
    name_prefix: '',
    install: true,
    install_dir: pg_pkglibdir,
  )
endif

yaap_core_unit_test = executable('yaap_core_unit_test',
  ['tests/yaap_core_unit.cpp'],
  include_directories: include_directories('src/core'),
  link_with: yaap_core,
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_core_unit', yaap_core_unit_test, timeout: 30)

yaap_kernel_bench = executable('yaap_kernel_bench',
  ['tests/yaap_kernel_bench.cpp'],
  include_directories: include_directories('src/core'),
  link_with: yaap_core,
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)

install_data(
  [
    'pg_yaap.control',
    'pg_yaap--1.0.sql',
  ],
  install_dir: join_paths(pg_sharedir, 'extension'),
)

# Execution trace unit tests exercise shared-memory per-worker buffers,
# overflow accounting, abnormal exit handling, and Chrome Trace JSON export.
execution_trace_unit_test = executable('execution_trace_unit_test',
  ['tests/execution_trace_unit.cpp',
   'src/executor/engine/parallel/pipeline/execution_trace.cpp'],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'pg_yaap_postgres.h'], install: false)
test('pg_yaap_execution_trace_unit', execution_trace_unit_test, timeout: 30)

# The queue and error tests use the production PG atomics in fork/mmap memory.
pipeline_task_queue_test = executable('pipeline_task_queue_test',
  ['tests/pipeline_task_queue.cpp', 'src/executor/engine/parallel/pipeline/dsm_task_queue.cpp'],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server], install: false)
test('pg_yaap_pipeline_task_queue', pipeline_task_queue_test, timeout: 40)

pipeline_error_protocol_test = executable('pipeline_error_protocol_test',
  'tests/pipeline_error_protocol.cpp',
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'pg_yaap_postgres.h'], install: false)
test('pg_yaap_pipeline_error_protocol', pipeline_error_protocol_test, timeout: 30)

pipeline_event_dag_test = executable('pipeline_event_dag_test',
  ['tests/pipeline_event_dag.cpp',
   'src/executor/engine/parallel/pipeline/physical_operator.cpp',
   'src/executor/engine/parallel/pipeline/meta_pipeline.cpp',
   'src/executor/engine/parallel/pipeline/task_scheduler.cpp',
   'src/executor/engine/parallel/pipeline/dsm_task_queue.cpp'],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'pg_yaap_postgres.h'], install: false)
test('pg_yaap_pipeline_event_dag', pipeline_event_dag_test, timeout: 30)

data_chunk_vector_unit_test = executable('data_chunk_vector_unit_test',
  ['tests/data_chunk_vector_unit.cpp',
   'src/executor/engine/parallel/pipeline/physical_operator.cpp',
   'src/executor/engine/parallel/pipeline/meta_pipeline.cpp',
   'src/executor/engine/parallel/pipeline/pipeline_expr_eval.cpp',
   'src/executor/engine/parallel/pipeline/physical_filter.cpp'],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'pg_yaap_postgres.h'], install: false)
test('pg_yaap_data_chunk_vector_unit', data_chunk_vector_unit_test, timeout: 30)

test('pg_yaap_layer_deps',
  find_program('scripts/check_layer_deps.sh'),
  workdir: meson.current_source_dir(),
  timeout: 15)
