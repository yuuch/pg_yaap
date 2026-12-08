#pragma once

#include "types/decimal.hpp"

#include <cstdint>

namespace yaap::core {

enum class WindowRangeOffsetKind : uint8_t {
	NONE = 0,
	INT64 = 1,
	DECIMAL_WIDE = 2,
	FLOAT64 = 3,
	INTERVAL = 4,
};

struct WindowRangeOffset {
	WindowRangeOffsetKind kind = WindowRangeOffsetKind::NONE;
	bool is_null = false;
	bool is_negative = false;
	bool is_nan = false;
	int8_t decimal_scale = 0;
	int8_t inf_sign = 0; /* -1, 0, +1 for +/-Infinity */
	int64_t i64_val = 0;
	NumericWideInt wide_val = 0;
	double f64_val = 0.0;
	uint8_t interval_bytes[16]{};
};

}  // namespace yaap::core
