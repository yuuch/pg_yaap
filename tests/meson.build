yaap_core_unit_test = executable('yaap_core_unit_test',
  files('yaap_core_unit.cpp'),
  include_directories: [yaap_core_inc, yaap_optimizer_inc],
  link_with: [yaap_core, yaap_optimizer],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_core_unit', yaap_core_unit_test, timeout: 30)

yaap_kernel_bench = executable('yaap_kernel_bench',
  files('yaap_kernel_bench.cpp'),
  include_directories: yaap_core_inc,
  link_with: yaap_core,
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)

yaap_decimal_special_bench = executable('yaap_decimal_special_bench',
  files('decimal_special_bench.cpp'),
  include_directories: yaap_core_inc,
  link_with: yaap_core,
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)

if yaap_jit_enabled
  yaap_jit_phase0_bench = executable('yaap_jit_phase0_bench',
    files('yaap_jit_phase0_bench.cpp'),
    include_directories: [yaap_core_inc, include_directories('../src/executor')],
    link_with: yaap_core,
    cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
    install: false)
  test('pg_yaap_jit_phase0_unit',
    yaap_jit_phase0_bench,
    args: [yaap_llvmjit.full_path()],
    depends: [yaap_llvmjit],
    timeout: 45)
endif

# Execution trace unit tests exercise shared-memory per-worker buffers,
# overflow accounting, abnormal exit handling, and Chrome Trace JSON export.
execution_trace_unit_test = executable('execution_trace_unit_test',
  [files('execution_trace_unit.cpp'), yaap_test_execution_trace_src],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_execution_trace_unit', execution_trace_unit_test, timeout: 30)

# The queue test uses the production PG atomics in fork/mmap memory.
pipeline_task_queue_test = executable('pipeline_task_queue_test',
  [files('pipeline_task_queue.cpp'), yaap_test_dsm_task_queue_src],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server],
  install: false)
test('pg_yaap_pipeline_task_queue', pipeline_task_queue_test, timeout: 40)

pipeline_event_dag_test = executable('pipeline_event_dag_test',
  [files('pipeline_event_dag.cpp'), yaap_test_event_dag_srcs],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_pipeline_event_dag', pipeline_event_dag_test, timeout: 30)

data_chunk_vector_unit_test = executable('data_chunk_vector_unit_test',
  [files('data_chunk_vector_unit.cpp'),
   yaap_test_data_chunk_runtime_srcs,
   yaap_test_physical_filter_src],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_data_chunk_vector_unit', data_chunk_vector_unit_test, timeout: 30)

compiled_plan_arena_unit_test = executable('compiled_plan_arena_unit_test',
  files('compiled_plan_arena_unit.cpp'),
  include_directories: [yaap_core_inc],
  link_with: [yaap_core],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_compiled_plan_arena_unit', compiled_plan_arena_unit_test, timeout: 30)

release_qual_core_compiler_unit_test = executable('release_qual_core_compiler_unit_test',
  files('release_qual_core_compiler_unit.cpp'),
  include_directories: [yaap_core_inc, yaap_optimizer_inc],
  link_with: [yaap_core, yaap_optimizer],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_release_qual_core_compiler_unit', release_qual_core_compiler_unit_test, timeout: 30)

prefix_sort_unit_test = executable('prefix_sort_unit_test',
  [files('prefix_sort_unit.cpp'), files('../src/executor/row_store/tuple_data_layout.cpp')],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG', '-I' + pg_includedir_server,
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_prefix_sort_unit', prefix_sort_unit_test, timeout: 30)

yaap_segment_selftest = shared_module(
  'yaap_segment_selftest',
  [files('yaap_segment_selftest.cpp'),
   yaap_test_buffer_manager_srcs,
   yaap_test_row_store_tdc_srcs],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: common_cpp_args + ['-UNDEBUG'],
  link_args: pg_yaap_link_args,
  name_prefix: '',
  install: false,
)

test('pg_yaap_layer_deps',
  find_program('../scripts/check_layer_deps.sh'),
  workdir: meson.project_source_root(),
  timeout: 15)

if yaap_jit_enabled
  yaap_jit_all_phases_bench = executable('yaap_jit_all_phases_bench',
    files('yaap_jit_all_phases_bench.cpp'),
    include_directories: [yaap_core_inc, include_directories('../src/executor')],
    link_with: yaap_core,
    cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
    install: false)
  test('pg_yaap_jit_all_phases_unit',
    yaap_jit_all_phases_bench,
    args: [yaap_llvmjit.full_path()],
    depends: [yaap_llvmjit],
    timeout: 45)
endif
