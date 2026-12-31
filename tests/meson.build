yaap_core_unit_test = executable('yaap_core_unit_test',
  files(
    'yaap_core_unit.cpp',
    'yaap_core_unit_part1.cpp',
    'yaap_core_unit_part2.cpp',
    'yaap_core_unit_part3.cpp',
    'yaap_core_unit_part4.cpp',
  ),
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

# Execution trace unit tests exercise shared-memory per-worker buffers,
# overflow accounting, abnormal exit handling, and Chrome Trace JSON export.
execution_trace_unit_test = executable('execution_trace_unit_test',
  [files('execution_trace_unit.cpp'), yaap_test_execution_trace_src],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG'] + pg_cppflags_sys + pg_sys_inc_args + [
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_execution_trace_unit', execution_trace_unit_test, timeout: 30)

# The queue test uses the production PG atomics in fork/mmap memory.
pipeline_task_queue_test = executable('pipeline_task_queue_test',
  [files('pipeline_task_queue.cpp'), yaap_test_dsm_task_queue_src],
  include_directories: pg_yaap_inc,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG'] + pg_cppflags_sys + pg_sys_inc_args,
  install: false)
test('pg_yaap_pipeline_task_queue', pipeline_task_queue_test, timeout: 40)

pipeline_event_dag_test = executable('pipeline_event_dag_test',
  [files('pipeline_event_dag.cpp'), yaap_test_event_dag_srcs],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG'] + pg_cppflags_sys + pg_sys_inc_args + [
             '-include', 'postgres/compat/pg_yaap_postgres.h'],
  install: false)
test('pg_yaap_pipeline_event_dag', pipeline_event_dag_test, timeout: 30)

data_chunk_vector_unit_test = executable('data_chunk_vector_unit_test',
  [files('data_chunk_vector_unit.cpp'),
   yaap_test_data_chunk_runtime_srcs,
   yaap_test_physical_filter_src],
  include_directories: pg_yaap_inc,
  link_with: yaap_core,
  cpp_args: pg_yaap_optimize_args + ['-UNDEBUG'] + pg_cppflags_sys + pg_sys_inc_args + [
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
  [files(
     'release_qual_core_compiler_unit.cpp',
     'release_qual_core_compiler_unit_part1.cpp',
     'release_qual_core_compiler_unit_part2.cpp',
     'release_qual_core_compiler_unit_part3.cpp',
     'release_qual_core_compiler_unit_part4.cpp',
     'release_qual_core_compiler_unit_part5.cpp',
   ),
   files('../src/executor/row_store/tuple_data_layout.cpp')],
  include_directories: pg_yaap_inc,
  link_with: [yaap_core, yaap_optimizer, yaap_executor_compiler],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_release_qual_core_compiler_unit', release_qual_core_compiler_unit_test, timeout: 30)

test_pg_cpp_args = pg_yaap_optimize_args + ['-UNDEBUG'] + pg_cppflags_sys + pg_sys_inc_args + [
  '-include', 'postgres/compat/pg_yaap_postgres.h']

test_tuple_data_layout = static_library('test_tuple_data_layout',
  files('../src/executor/row_store/tuple_data_layout.cpp'),
  include_directories: pg_yaap_inc,
  cpp_args: test_pg_cpp_args,
  install: false)

prefix_sort_unit_test = executable('prefix_sort_unit_test',
  files('prefix_sort_unit.cpp'),
  include_directories: pg_yaap_inc,
  link_with: [yaap_core, test_tuple_data_layout],
  cpp_args: test_pg_cpp_args,
  install: false)
test('pg_yaap_prefix_sort_unit', prefix_sort_unit_test, timeout: 30)

executor_infra_unit_test = executable('executor_infra_unit_test',
  [files('executor_infra_unit.cpp'),
   files('../src/executor/row_store/tuple_data_collection.cpp')],
  include_directories: pg_yaap_inc,
  link_with: [yaap_core, test_tuple_data_layout],
  cpp_args: test_pg_cpp_args,
  install: false)
test('pg_yaap_executor_infra_unit', executor_infra_unit_test, timeout: 30)

yaap_segment_selftest = shared_module(
  'yaap_segment_selftest',
  [files('yaap_segment_selftest.cpp'),
   files('../src/postgres/compat/pg_dsm_compat.c'),
   yaap_test_buffer_manager_srcs,
   yaap_test_row_store_tdc_srcs],
  include_directories: pg_yaap_inc,
  dependencies: pg_icu_dep,
  link_with: yaap_core,
  c_args: common_c_args,
  cpp_args: common_cpp_args + ['-UNDEBUG'],
  link_args: pg_yaap_link_args,
  name_prefix: '',
  name_suffix: pg_mod_name_suffix,
  install: false,
)

if yaap_jit_enabled
  dl_dep = cxx.find_library('dl', required: false)
  deform_pic_jit_unit_test = executable('deform_pic_jit_unit_test',
    files('deform_pic_jit_unit.cpp'),
    include_directories: [yaap_core_inc, include_directories('../src/executor')],
    dependencies: dl_dep,
    link_with: yaap_core,
    cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
    install: false)
  test('pg_yaap_deform_pic_jit_unit',
    deform_pic_jit_unit_test,
    args: [yaap_llvmjit.full_path()],
    depends: [yaap_llvmjit],
    timeout: 30)
endif

test('pg_yaap_layer_deps',
  find_program('../scripts/check_layer_deps.sh'),
  workdir: meson.project_source_root(),
  timeout: 15)
