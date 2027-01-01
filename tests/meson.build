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

compiled_plan_arena_unit_test = executable('compiled_plan_arena_unit_test',
  files('compiled_plan_arena_unit.cpp'),
  include_directories: [yaap_core_inc],
  link_with: [yaap_core],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_compiled_plan_arena_unit', compiled_plan_arena_unit_test, timeout: 30)

standalone_tuple_data_layout = static_library('standalone_tuple_data_layout',
  files('../src/executor/row_store/tuple_data_layout.cpp'),
  include_directories: pg_yaap_inc,
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)

release_qual_core_compiler_unit_test = executable('release_qual_core_compiler_unit_test',
  files(
    'release_qual_core_compiler_unit.cpp',
    'release_qual_core_compiler_unit_part1.cpp',
    'release_qual_core_compiler_unit_part2.cpp',
    'release_qual_core_compiler_unit_part3.cpp',
    'release_qual_core_compiler_unit_part4.cpp',
    'release_qual_core_compiler_unit_part5.cpp',
  ),
  include_directories: pg_yaap_inc,
  link_with: [yaap_core, yaap_optimizer, yaap_executor_compiler, standalone_tuple_data_layout],
  cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
  install: false)
test('pg_yaap_release_qual_core_compiler_unit', release_qual_core_compiler_unit_test, timeout: 30)

# Force whole-archive linkage of every standalone TU against standard C/C++
# libraries only (no `-bundle_loader postgres` or PG headers/libs) so any
# hidden `extern "C"` forward declaration of a PG symbol fails at link time.
yaap_standalone_link_verify = executable('yaap_standalone_link_verify',
  files('standalone_link_verify.cpp'),
  link_whole: [yaap_core, yaap_optimizer, yaap_executor_compiler, standalone_tuple_data_layout],
  cpp_args: yaap_core_cpp_args,
  install: false)
test('pg_yaap_standalone_link_verify', yaap_standalone_link_verify, timeout: 15)

if llvm_config.found()
  deform_pic_jit_unit_test = executable('deform_pic_jit_unit_test',
    files('deform_pic_jit_unit.cpp'),
    include_directories: [yaap_core_inc, include_directories('../src/executor')],
    link_with: [yaap_core, yaap_llvmjit],
    cpp_args: yaap_core_cpp_args + ['-UNDEBUG'],
    link_args: llvm_ldflags + llvm_libs,
    install: false)
  test('pg_yaap_deform_pic_jit_unit',
    deform_pic_jit_unit_test,
    timeout: 30)
endif

if not standalone_no_pg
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
endif

test('pg_yaap_layer_deps',
  find_program('../scripts/check_layer_deps.sh'),
  workdir: meson.project_source_root(),
  timeout: 15)

boundary_ratchet_deps = [yaap_core, yaap_optimizer, yaap_executor_compiler]
if llvm_config.found()
  boundary_ratchet_deps += [yaap_llvmjit]
endif
test('pg_yaap_boundary_ratchet',
  find_program('python3'),
  args: [
    files('../scripts/check_pg_boundary_ratchet.py'),
    '--build-dir',
    meson.project_build_root(),
  ],
  depends: boundary_ratchet_deps,
  workdir: meson.project_source_root(),
  timeout: 30)
