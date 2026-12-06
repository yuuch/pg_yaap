yaap_optimizer_sources = files(
  'trace_logger.cpp',
)

subdir('planner')
subdir('logical')
subdir('rules')
subdir('physical')

yaap_optimizer_inc = include_directories('..', '.')

yaap_optimizer = static_library(
  'yaap_optimizer',
  yaap_optimizer_sources,
  include_directories: [yaap_core_inc, yaap_optimizer_inc],
  link_with: yaap_core,
  cpp_args: yaap_core_cpp_args,
  install: false,
)
