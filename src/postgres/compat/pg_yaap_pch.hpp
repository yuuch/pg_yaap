#ifndef PG_YAAP_PCH_HPP
#define PG_YAAP_PCH_HPP

/*
 * Precompiled header for pg_yaap C++ translation units that interact with
 * PostgreSQL server headers. Replaces `-include postgres/compat/pg_yaap_postgres.h`
 * on targets that enable `cpp_pch`, avoiding repeated parsing of PostgreSQL
 * server headers and high-frequency C++20 standard library headers.
 */
#include "postgres/compat/pg_yaap_postgres.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#endif /* PG_YAAP_PCH_HPP */
