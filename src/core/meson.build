yaap_core_sources = []
yaap_core_kernel_sources = []

subdir('types')
subdir('vector')
subdir('eval')
subdir('expression')
subdir('functions')

yaap_core_inc = include_directories('.')

yaap_core_base_cpp_args = [
  '-std=c++20',
  '-fPIC',
  '-fvisibility=hidden',
  '-fvisibility-inlines-hidden',
]
yaap_core_cpp_args = yaap_core_base_cpp_args + pg_yaap_optimize_args
yaap_core_kernel_cpp_args = yaap_core_base_cpp_args + pg_yaap_hot_optimize_args

yaap_core_kernels = static_library(
  'yaap_core_kernels',
  yaap_core_kernel_sources,
  include_directories: yaap_core_inc,
  cpp_args: yaap_core_kernel_cpp_args,
  install: false,
)

yaap_core = static_library(
  'yaap_core',
  yaap_core_sources,
  include_directories: yaap_core_inc,
  link_whole: [yaap_core_kernels],
  cpp_args: yaap_core_cpp_args,
  install: false,
)
