yaap_core_sources = []

subdir('types')
subdir('vector')
subdir('expression')
subdir('functions')

yaap_core_inc = include_directories('.')

yaap_core_cpp_args = [
  '-std=c++17',
  '-fPIC',
  '-fvisibility=hidden',
  '-fvisibility-inlines-hidden',
] + pg_yaap_optimize_args

yaap_core = static_library(
  'yaap_core',
  yaap_core_sources,
  include_directories: yaap_core_inc,
  cpp_args: yaap_core_cpp_args,
  install: false,
)
