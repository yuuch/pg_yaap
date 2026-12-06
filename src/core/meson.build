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
  '-O3',
  '-ftree-vectorize',
  '-funroll-loops',
  '-fno-math-errno',
]
if pg_yaap_march != ''
  yaap_core_cpp_args += ['-march=' + pg_yaap_march]
endif

yaap_core = static_library(
  'yaap_core',
  yaap_core_sources,
  include_directories: yaap_core_inc,
  cpp_args: yaap_core_cpp_args,
  install: false,
)
