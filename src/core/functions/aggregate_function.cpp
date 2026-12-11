#include "functions/aggregate_function.hpp"
#include "functions/kernels/kernel_common.hpp"

#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace yaap::core {

namespace {

std::string
ToLowerAscii(const std::string &s)
{
	std::string out = s;
	for (char &ch : out)
		ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
	return out;
}

/* -------------------------------------------------------------------------
 * Bool aggregates: bool_and / every, bool_or
 * ------------------------------------------------------------------------- */
struct BoolAggState {
	uint8_t has_val;
	uint8_t val;
	uint8_t _pad[6];
};
static_assert(sizeof(BoolAggState) == 8 && alignof(BoolAggState) <= 8);

template <bool IsAnd>
void
BoolAggInit(uint8_t *state) noexcept
{
	BoolAggState s{};
	s.has_val = 0;
	s.val = IsAnd ? 1 : 0;
	std::memcpy(state, &s, sizeof(s));
}

template <bool IsAnd>
void
BoolAggUpdate(uint8_t *state, const void *input_value, bool is_null) noexcept
{
	if (is_null || input_value == nullptr)
		return;
	uint8_t raw = 0;
	std::memcpy(&raw, input_value, sizeof(raw));
	const uint8_t b = raw != 0 ? 1 : 0;
	BoolAggState s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
	{
		s.has_val = 1;
		s.val = b;
	}
	else if constexpr (IsAnd)
	{
		s.val = static_cast<uint8_t>(s.val & b);
	}
	else
	{
		s.val = static_cast<uint8_t>(s.val | b);
	}
	std::memcpy(state, &s, sizeof(s));
}

template <bool IsAnd>
void
BoolAggCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	BoolAggState src{};
	std::memcpy(&src, src_state, sizeof(src));
	if (src.has_val == 0)
		return;
	BoolAggState dst{};
	std::memcpy(&dst, dst_state, sizeof(dst));
	if (dst.has_val == 0)
	{
		dst.has_val = 1;
		dst.val = src.val;
	}
	else if constexpr (IsAnd)
	{
		dst.val = static_cast<uint8_t>(dst.val & src.val);
	}
	else
	{
		dst.val = static_cast<uint8_t>(dst.val | src.val);
	}
	std::memcpy(dst_state, &dst, sizeof(dst));
}

bool
BoolAggFinalize(const uint8_t *state, void *out_value) noexcept
{
	BoolAggState s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
		return false;
	const uint8_t out_b = s.val != 0 ? 1 : 0;
	std::memcpy(out_value, &out_b, sizeof(out_b));
	return true;
}

/* -------------------------------------------------------------------------
 * Bitwise aggregates: bit_and, bit_or, bit_xor across INT16 / INT32 / INT64
 * Unsigned exact-width accumulation guarantees well-defined negative bits.
 * ------------------------------------------------------------------------- */
enum class BitAggKind : uint8_t {
	AND = 0,
	OR = 1,
	XOR = 2,
};

struct BitAggState {
	uint64_t acc;
	uint8_t has_val;
	uint8_t _pad[7];
};
static_assert(sizeof(BitAggState) == 16 && alignof(BitAggState) == 8);

template <typename SignedT, BitAggKind Kind>
void
BitAggInit(uint8_t *state) noexcept
{
	BitAggState s{};
	std::memcpy(state, &s, sizeof(s));
}

template <typename UnsignedT, BitAggKind Kind>
inline UnsignedT
ApplyBitOp(UnsignedT lhs, UnsignedT rhs) noexcept
{
	if constexpr (Kind == BitAggKind::AND)
		return static_cast<UnsignedT>(lhs & rhs);
	else if constexpr (Kind == BitAggKind::OR)
		return static_cast<UnsignedT>(lhs | rhs);
	else
		return static_cast<UnsignedT>(lhs ^ rhs);
}

template <typename SignedT, BitAggKind Kind>
void
BitAggUpdate(uint8_t *state, const void *input_value, bool is_null) noexcept
{
	if (is_null || input_value == nullptr)
		return;
	using UnsignedT = std::make_unsigned_t<SignedT>;
	SignedT typed_val{};
	std::memcpy(&typed_val, input_value, sizeof(SignedT));
	const UnsignedT uval = static_cast<UnsignedT>(typed_val);

	BitAggState s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
	{
		s.has_val = 1;
		s.acc = static_cast<uint64_t>(uval);
	}
	else
	{
		const UnsignedT cur = static_cast<UnsignedT>(s.acc);
		s.acc = static_cast<uint64_t>(ApplyBitOp<UnsignedT, Kind>(cur, uval));
	}
	std::memcpy(state, &s, sizeof(s));
}

template <typename SignedT, BitAggKind Kind>
void
BitAggCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	BitAggState src{};
	std::memcpy(&src, src_state, sizeof(src));
	if (src.has_val == 0)
		return;
	using UnsignedT = std::make_unsigned_t<SignedT>;
	BitAggState dst{};
	std::memcpy(&dst, dst_state, sizeof(dst));
	if (dst.has_val == 0)
	{
		dst.has_val = 1;
		dst.acc = static_cast<uint64_t>(static_cast<UnsignedT>(src.acc));
	}
	else
	{
		const UnsignedT d = static_cast<UnsignedT>(dst.acc);
		const UnsignedT s = static_cast<UnsignedT>(src.acc);
		dst.acc = static_cast<uint64_t>(ApplyBitOp<UnsignedT, Kind>(d, s));
	}
	std::memcpy(dst_state, &dst, sizeof(dst));
}

template <typename SignedT>
bool
BitAggFinalize(const uint8_t *state, void *out_value) noexcept
{
	BitAggState s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
		return false;
	using UnsignedT = std::make_unsigned_t<SignedT>;
	const UnsignedT uout = static_cast<UnsignedT>(s.acc);
	const SignedT sout = static_cast<SignedT>(uout);
	std::memcpy(out_value, &sout, sizeof(SignedT));
	return true;
}

template <typename SignedT, BitAggKind Kind>
AggregateFunction
MakeBitAggEntry(const char *canonical_name,
				const char *sql_name,
				LogicalTypeId tid,
				PhysicalType phys)
{
	AggregateFunction fn{};
	fn.canonical_name = canonical_name;
	fn.agg_hash = Fnv1a64(canonical_name);
	fn.name = sql_name;
	fn.arg_type_id = tid;
	fn.return_type_id = tid;
	fn.input_phys = phys;
	fn.output_phys = phys;
	fn.state_size = static_cast<uint16_t>(sizeof(BitAggState));
	fn.state_align = static_cast<uint16_t>(alignof(BitAggState));
	fn.is_generic_callback = true;
	fn.init_state = &BitAggInit<SignedT, Kind>;
	fn.update = &BitAggUpdate<SignedT, Kind>;
	fn.combine = &BitAggCombine<SignedT, Kind>;
	fn.finalize = &BitAggFinalize<SignedT>;
	return fn;
}

/* -------------------------------------------------------------------------
 * Floating-point SUM(float4/float8), MIN/MAX(float4/float8),
 * AVG/VAR_POP/VAR_SAMP/STDDEV_POP/STDDEV_SAMP(float4/float8),
 * and CORR/COVAR_POP/COVAR_SAMP(float8, float8).
 * ------------------------------------------------------------------------- */
template <typename FloatT>
struct FloatSumState {
	FloatT sum;
	uint8_t has_val;
	uint8_t overflow;
	uint8_t _pad[sizeof(FloatT) == 4 ? 2 : 6];
};

template <typename FloatT>
void
FloatSumInit(uint8_t *state) noexcept
{
	FloatSumState<FloatT> s{};
	std::memcpy(state, &s, sizeof(s));
}

template <typename FloatT>
void
FloatSumUpdate(uint8_t *state, const void *input_value, bool is_null) noexcept
{
	if (is_null || input_value == nullptr)
		return;
	FloatT v{};
	std::memcpy(&v, input_value, sizeof(v));
	FloatSumState<FloatT> s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
	{
		s.has_val = 1;
		s.sum = v;
	}
	else
	{
		const FloatT prev = s.sum;
		s.sum = static_cast<FloatT>(prev + v);
		if (YAAP_UNLIKELY(std::isinf(s.sum) && !std::isinf(prev) && !std::isinf(v)))
			s.overflow = 1;
	}
	std::memcpy(state, &s, sizeof(s));
}

template <typename FloatT>
void
FloatSumCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	FloatSumState<FloatT> src{};
	std::memcpy(&src, src_state, sizeof(src));
	if (src.has_val == 0)
		return;
	FloatSumState<FloatT> dst{};
	std::memcpy(&dst, dst_state, sizeof(dst));
	dst.overflow = static_cast<uint8_t>(dst.overflow | src.overflow);
	if (dst.has_val == 0)
	{
		dst.has_val = 1;
		dst.sum = src.sum;
	}
	else
	{
		const FloatT prev = dst.sum;
		dst.sum = static_cast<FloatT>(prev + src.sum);
		if (YAAP_UNLIKELY(std::isinf(dst.sum) && !std::isinf(prev) && !std::isinf(src.sum)))
			dst.overflow = 1;
	}
	std::memcpy(dst_state, &dst, sizeof(dst));
}

template <typename FloatT>
bool
FloatSumHasOverflow(const uint8_t *state) noexcept
{
	FloatSumState<FloatT> s{};
	std::memcpy(&s, state, sizeof(s));
	return s.overflow != 0;
}

template <typename FloatT>
bool
FloatSumFinalize(const uint8_t *state, void *out_value) noexcept
{
	FloatSumState<FloatT> s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
		return false;
	std::memcpy(out_value, &s.sum, sizeof(s.sum));
	return true;
}

template <typename FloatT>
inline int
CompareFloatTotalOrderPg(FloatT a, FloatT b) noexcept
{
	if constexpr (std::is_same_v<FloatT, float>)
		return kernels::CompareFloatPg(a, b);
	else
		return kernels::CompareDoublePg(a, b);
}

template <typename FloatT, bool IsMax>
void
FloatMinMaxUpdate(uint8_t *state, const void *input_value, bool is_null) noexcept
{
	if (is_null || input_value == nullptr)
		return;
	FloatT v{};
	std::memcpy(&v, input_value, sizeof(v));
	FloatSumState<FloatT> s{};
	std::memcpy(&s, state, sizeof(s));
	if (s.has_val == 0)
	{
		s.has_val = 1;
		s.sum = v;
	}
	else
	{
		const int cmp = CompareFloatTotalOrderPg<FloatT>(v, s.sum);
		if (IsMax ? (cmp > 0) : (cmp < 0))
			s.sum = v;
	}
	std::memcpy(state, &s, sizeof(s));
}

template <typename FloatT, bool IsMax>
void
FloatMinMaxCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	FloatSumState<FloatT> src{};
	std::memcpy(&src, src_state, sizeof(src));
	if (src.has_val == 0)
		return;
	FloatMinMaxUpdate<FloatT, IsMax>(dst_state, &src.sum, false);
}

enum class FloatStatKind : uint8_t {
	AVG = 0,
	VAR_POP = 1,
	VAR_SAMP = 2,
	STDDEV_POP = 3,
	STDDEV_SAMP = 4,
};

struct FloatAccumState {
	double n;
	double sx;
	double sxx;
	uint8_t overflow;
	uint8_t _pad[7];
};
static_assert(sizeof(FloatAccumState) == 32 && alignof(FloatAccumState) == 8);

void
FloatAccumInit(uint8_t *state) noexcept
{
	FloatAccumState s{};
	std::memcpy(state, &s, sizeof(s));
}

bool
FloatAccumHasOverflow(const uint8_t *state) noexcept
{
	FloatAccumState s{};
	std::memcpy(&s, state, sizeof(s));
	return s.overflow != 0;
}

template <typename FloatT>
void
FloatAccumUpdate(uint8_t *state, const void *input_value, bool is_null) noexcept
{
	if (is_null || input_value == nullptr)
		return;
	FloatT raw{};
	std::memcpy(&raw, input_value, sizeof(raw));
	const double newval = static_cast<double>(raw);

	FloatAccumState s{};
	std::memcpy(&s, state, sizeof(s));
	const double prev_n = s.n;
	const double prev_sx = s.sx;
	s.n = prev_n + 1.0;
	s.sx = prev_sx + newval;
	if (prev_n > 0.0)
	{
		const double tmp = newval * s.n - s.sx;
		s.sxx += (tmp * tmp) / (s.n * prev_n);
		if (std::isinf(s.sx) || std::isinf(s.sxx))
		{
			if (!std::isinf(prev_sx) && !std::isinf(newval))
				s.overflow = 1;
			s.sxx = std::numeric_limits<double>::quiet_NaN();
		}
	}
	else
	{
		if (std::isnan(newval) || std::isinf(newval))
			s.sxx = std::numeric_limits<double>::quiet_NaN();
	}
	std::memcpy(state, &s, sizeof(s));
}

void
FloatAccumCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	FloatAccumState a{};
	FloatAccumState b{};
	std::memcpy(&a, dst_state, sizeof(a));
	std::memcpy(&b, src_state, sizeof(b));
	if (b.n == 0.0)
		return;
	if (a.n == 0.0)
	{
		std::memcpy(dst_state, &b, sizeof(b));
		return;
	}
	FloatAccumState out{};
	out.overflow = static_cast<uint8_t>(a.overflow | b.overflow);
	out.n = a.n + b.n;
	out.sx = a.sx + b.sx;
	if (YAAP_UNLIKELY(std::isinf(out.sx) && !std::isinf(a.sx) && !std::isinf(b.sx)))
		out.overflow = 1;
	const double tmp = (a.sx / a.n) - (b.sx / b.n);
	out.sxx = a.sxx + b.sxx + a.n * b.n * tmp * tmp / out.n;
	if (YAAP_UNLIKELY(std::isinf(out.sxx) && !std::isinf(a.sxx) && !std::isinf(b.sxx)))
		out.overflow = 1;
	if (std::isinf(out.sx) || std::isinf(out.sxx))
		out.sxx = std::numeric_limits<double>::quiet_NaN();
	std::memcpy(dst_state, &out, sizeof(out));
}

template <FloatStatKind Kind>
bool
FloatAccumFinalize(const uint8_t *state, void *out_value) noexcept
{
	FloatAccumState s{};
	std::memcpy(&s, state, sizeof(s));
	if constexpr (Kind == FloatStatKind::AVG)
	{
		if (s.n == 0.0)
			return false;
		const double res = s.sx / s.n;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatStatKind::VAR_POP || Kind == FloatStatKind::STDDEV_POP)
	{
		if (s.n == 0.0)
			return false;
		const double var = (s.sxx < 0.0) ? 0.0 : (s.sxx / s.n);
		const double res = (Kind == FloatStatKind::STDDEV_POP) ? std::sqrt(var) : var;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else
	{
		if (s.n <= 1.0)
			return false;
		const double var = (s.sxx < 0.0) ? 0.0 : (s.sxx / (s.n - 1.0));
		const double res = (Kind == FloatStatKind::STDDEV_SAMP) ? std::sqrt(var) : var;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
}

template <typename FloatT, FloatStatKind Kind>
AggregateFunction
MakeFloatStatAggEntry(const char *canonical_name,
					  const char *sql_name,
					  LogicalTypeId in_tid,
					  PhysicalType in_phys)
{
	AggregateFunction fn{};
	fn.canonical_name = canonical_name;
	fn.agg_hash = Fnv1a64(canonical_name);
	fn.name = sql_name;
	fn.arg_type_id = in_tid;
	fn.return_type_id = LogicalTypeId::DOUBLE;
	fn.input_phys = in_phys;
	fn.output_phys = PhysicalType::FLOAT64;
	fn.num_args = 1;
	fn.state_size = static_cast<uint16_t>(sizeof(FloatAccumState));
	fn.state_align = static_cast<uint16_t>(alignof(FloatAccumState));
	fn.is_generic_callback = true;
	fn.init_state = &FloatAccumInit;
	fn.update = &FloatAccumUpdate<FloatT>;
	fn.combine = &FloatAccumCombine;
	fn.finalize = &FloatAccumFinalize<Kind>;
	fn.has_overflow = &FloatAccumHasOverflow;
	return fn;
}

enum class FloatRegrKind : uint8_t {
	COVAR_POP = 0,
	COVAR_SAMP = 1,
	CORR = 2,
	REGR_COUNT = 3,
	REGR_SXX = 4,
	REGR_SYY = 5,
	REGR_SXY = 6,
	REGR_AVGX = 7,
	REGR_AVGY = 8,
	REGR_R2 = 9,
	REGR_SLOPE = 10,
	REGR_INTERCEPT = 11,
};

struct FloatRegrState {
	double n;
	double sx;
	double sxx;
	double sy;
	double syy;
	double sxy;
	uint8_t overflow;
	uint8_t _pad[7];
};
static_assert(sizeof(FloatRegrState) == 56 && alignof(FloatRegrState) == 8);

void
FloatRegrInit(uint8_t *state) noexcept
{
	FloatRegrState s{};
	std::memcpy(state, &s, sizeof(s));
}

bool
FloatRegrHasOverflow(const uint8_t *state) noexcept
{
	FloatRegrState s{};
	std::memcpy(&s, state, sizeof(s));
	return s.overflow != 0;
}

void
FloatRegrUpdate2(uint8_t *state,
				 const void *input1_y, bool is_null1,
				 const void *input2_x, bool is_null2) noexcept
{
	if (is_null1 || is_null2 || input1_y == nullptr || input2_x == nullptr)
		return;
	double newval_y = 0.0;
	double newval_x = 0.0;
	std::memcpy(&newval_y, input1_y, sizeof(newval_y));
	std::memcpy(&newval_x, input2_x, sizeof(newval_x));

	FloatRegrState s{};
	std::memcpy(&s, state, sizeof(s));
	const double prev_n = s.n;
	const double prev_sx = s.sx;
	const double prev_sy = s.sy;
	s.n = prev_n + 1.0;
	s.sx = prev_sx + newval_x;
	s.sy = prev_sy + newval_y;
	if (prev_n > 0.0)
	{
		const double tmpx = newval_x * s.n - s.sx;
		const double tmpy = newval_y * s.n - s.sy;
		const double scale = 1.0 / (s.n * prev_n);
		s.sxx += tmpx * tmpx * scale;
		s.syy += tmpy * tmpy * scale;
		s.sxy += tmpx * tmpy * scale;
		if (std::isinf(s.sx) || std::isinf(s.sxx) ||
			std::isinf(s.sy) || std::isinf(s.syy) || std::isinf(s.sxy))
		{
			if (((std::isinf(s.sx) || std::isinf(s.sxx)) &&
				 !std::isinf(prev_sx) && !std::isinf(newval_x)) ||
				((std::isinf(s.sy) || std::isinf(s.syy)) &&
				 !std::isinf(prev_sy) && !std::isinf(newval_y)) ||
				(std::isinf(s.sxy) &&
				 !std::isinf(prev_sx) && !std::isinf(newval_x) &&
				 !std::isinf(prev_sy) && !std::isinf(newval_y)))
			{
				s.overflow = 1;
			}
			if (std::isinf(s.sxx))
				s.sxx = std::numeric_limits<double>::quiet_NaN();
			if (std::isinf(s.syy))
				s.syy = std::numeric_limits<double>::quiet_NaN();
			if (std::isinf(s.sxy))
				s.sxy = std::numeric_limits<double>::quiet_NaN();
		}
	}
	else
	{
		if (std::isnan(newval_x) || std::isinf(newval_x))
			s.sxx = s.sxy = std::numeric_limits<double>::quiet_NaN();
		if (std::isnan(newval_y) || std::isinf(newval_y))
			s.syy = s.sxy = std::numeric_limits<double>::quiet_NaN();
	}
	std::memcpy(state, &s, sizeof(s));
}

void
FloatRegrCombine(uint8_t *dst_state, const uint8_t *src_state) noexcept
{
	FloatRegrState a{};
	FloatRegrState b{};
	std::memcpy(&a, dst_state, sizeof(a));
	std::memcpy(&b, src_state, sizeof(b));
	if (b.n == 0.0)
		return;
	if (a.n == 0.0)
	{
		std::memcpy(dst_state, &b, sizeof(b));
		return;
	}
	FloatRegrState out{};
	out.overflow = static_cast<uint8_t>(a.overflow | b.overflow);
	out.n = a.n + b.n;
	out.sx = a.sx + b.sx;
	if (YAAP_UNLIKELY(std::isinf(out.sx) && !std::isinf(a.sx) && !std::isinf(b.sx)))
		out.overflow = 1;
	const double tmpx = (a.sx / a.n) - (b.sx / b.n);
	out.sxx = a.sxx + b.sxx + a.n * b.n * tmpx * tmpx / out.n;
	if (YAAP_UNLIKELY(std::isinf(out.sxx) && !std::isinf(a.sxx) && !std::isinf(b.sxx)))
		out.overflow = 1;

	out.sy = a.sy + b.sy;
	if (YAAP_UNLIKELY(std::isinf(out.sy) && !std::isinf(a.sy) && !std::isinf(b.sy)))
		out.overflow = 1;
	const double tmpy = (a.sy / a.n) - (b.sy / b.n);
	out.syy = a.syy + b.syy + a.n * b.n * tmpy * tmpy / out.n;
	if (YAAP_UNLIKELY(std::isinf(out.syy) && !std::isinf(a.syy) && !std::isinf(b.syy)))
		out.overflow = 1;

	out.sxy = a.sxy + b.sxy + a.n * b.n * tmpx * tmpy / out.n;
	if (YAAP_UNLIKELY(std::isinf(out.sxy) && !std::isinf(a.sxy) && !std::isinf(b.sxy)))
		out.overflow = 1;

	if (std::isinf(out.sxx))
		out.sxx = std::numeric_limits<double>::quiet_NaN();
	if (std::isinf(out.syy))
		out.syy = std::numeric_limits<double>::quiet_NaN();
	if (std::isinf(out.sxy))
		out.sxy = std::numeric_limits<double>::quiet_NaN();
	std::memcpy(dst_state, &out, sizeof(out));
}

template <FloatRegrKind Kind>
bool
FloatRegrFinalize(const uint8_t *state, void *out_value) noexcept
{
	FloatRegrState s{};
	std::memcpy(&s, state, sizeof(s));
	if constexpr (Kind == FloatRegrKind::COVAR_POP)
	{
		if (s.n < 1.0)
			return false;
		const double res = s.sxy / s.n;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::COVAR_SAMP)
	{
		if (s.n < 2.0)
			return false;
		const double res = s.sxy / (s.n - 1.0);
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::CORR)
	{
		if (s.n < 1.0 || s.sxx == 0.0 || s.syy == 0.0)
			return false;
		const double res = s.sxy / std::sqrt(s.sxx * s.syy);
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_COUNT)
	{
		const int64_t cnt = static_cast<int64_t>(s.n);
		std::memcpy(out_value, &cnt, sizeof(cnt));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_SXX)
	{
		if (s.n < 1.0)
			return false;
		std::memcpy(out_value, &s.sxx, sizeof(s.sxx));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_SYY)
	{
		if (s.n < 1.0)
			return false;
		std::memcpy(out_value, &s.syy, sizeof(s.syy));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_SXY)
	{
		if (s.n < 1.0)
			return false;
		std::memcpy(out_value, &s.sxy, sizeof(s.sxy));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_AVGX)
	{
		if (s.n < 1.0)
			return false;
		const double res = s.sx / s.n;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_AVGY)
	{
		if (s.n < 1.0)
			return false;
		const double res = s.sy / s.n;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_R2)
	{
		if (s.n < 1.0 || s.sxx == 0.0)
			return false;
		const double res = (s.syy == 0.0) ? 1.0 : ((s.sxy * s.sxy) / (s.sxx * s.syy));
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else if constexpr (Kind == FloatRegrKind::REGR_SLOPE)
	{
		if (s.n < 1.0 || s.sxx == 0.0)
			return false;
		const double res = s.sxy / s.sxx;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
	else
	{
		if (s.n < 1.0 || s.sxx == 0.0)
			return false;
		const double res = (s.sy - s.sx * s.sxy / s.sxx) / s.n;
		std::memcpy(out_value, &res, sizeof(res));
		return true;
	}
}

template <FloatRegrKind Kind>
AggregateFunction
MakeFloatRegrAggEntry(const char *canonical_name, const char *sql_name)
{
	AggregateFunction fn{};
	fn.canonical_name = canonical_name;
	fn.agg_hash = Fnv1a64(canonical_name);
	fn.name = sql_name;
	fn.arg_type_id = LogicalTypeId::DOUBLE;
	fn.arg2_type_id = LogicalTypeId::DOUBLE;
	fn.return_type_id = (Kind == FloatRegrKind::REGR_COUNT)
		? LogicalTypeId::BIGINT : LogicalTypeId::DOUBLE;
	fn.input_phys = PhysicalType::FLOAT64;
	fn.input2_phys = PhysicalType::FLOAT64;
	fn.output_phys = (Kind == FloatRegrKind::REGR_COUNT)
		? PhysicalType::INT64 : PhysicalType::FLOAT64;
	fn.num_args = 2;
	fn.state_size = static_cast<uint16_t>(sizeof(FloatRegrState));
	fn.state_align = static_cast<uint16_t>(alignof(FloatRegrState));
	fn.is_generic_callback = true;
	fn.init_state = &FloatRegrInit;
	fn.update2 = &FloatRegrUpdate2;
	fn.combine = &FloatRegrCombine;
	fn.finalize = &FloatRegrFinalize<Kind>;
	/* PG uses int8inc_float8_float8 for regr_count, so regr_count never raises float overflow. */
	fn.has_overflow = (Kind == FloatRegrKind::REGR_COUNT) ? nullptr : &FloatRegrHasOverflow;
	return fn;
}

template <typename FloatT>
AggregateFunction
MakeFloatSumEntry(const char *canonical_name, LogicalTypeId tid, PhysicalType phys)
{
	AggregateFunction fn{};
	fn.canonical_name = canonical_name;
	fn.agg_hash = Fnv1a64(canonical_name);
	fn.name = "sum";
	fn.arg_type_id = tid;
	fn.return_type_id = tid;
	fn.input_phys = phys;
	fn.output_phys = phys;
	fn.num_args = 1;
	fn.state_size = static_cast<uint16_t>(sizeof(FloatSumState<FloatT>));
	fn.state_align = static_cast<uint16_t>(alignof(FloatSumState<FloatT>));
	fn.is_generic_callback = true;
	fn.init_state = &FloatSumInit<FloatT>;
	fn.update = &FloatSumUpdate<FloatT>;
	fn.combine = &FloatSumCombine<FloatT>;
	fn.finalize = &FloatSumFinalize<FloatT>;
	fn.has_overflow = &FloatSumHasOverflow<FloatT>;
	return fn;
}

template <typename FloatT, bool IsMax>
AggregateFunction
MakeFloatMinMaxEntry(const char *canonical_name,
					 const char *sql_name,
					 LogicalTypeId tid,
					 PhysicalType phys)
{
	AggregateFunction fn{};
	fn.canonical_name = canonical_name;
	fn.agg_hash = Fnv1a64(canonical_name);
	fn.name = sql_name;
	fn.arg_type_id = tid;
	fn.return_type_id = tid;
	fn.input_phys = phys;
	fn.output_phys = phys;
	fn.num_args = 1;
	fn.state_size = static_cast<uint16_t>(sizeof(FloatSumState<FloatT>));
	fn.state_align = static_cast<uint16_t>(alignof(FloatSumState<FloatT>));
	fn.is_generic_callback = true;
	fn.init_state = &FloatSumInit<FloatT>;
	fn.update = &FloatMinMaxUpdate<FloatT, IsMax>;
	fn.combine = &FloatMinMaxCombine<FloatT, IsMax>;
	fn.finalize = &FloatSumFinalize<FloatT>;
	return fn;
}

}  // namespace

const AggregateRegistry &
AggregateRegistry::Instance()
{
	static const AggregateRegistry instance;
	return instance;
}

AggregateRegistry::AggregateRegistry()
{
	RegisterBuiltins();
}

void
AggregateRegistry::RegisterFunction(AggregateFunction fn)
{
	if (fn.canonical_name == nullptr || fn.canonical_name[0] == '\0' || fn.agg_hash == 0)
		throw std::invalid_argument("AggregateRegistry::RegisterFunction invalid entry");
	const size_t idx = functions_.size();
	auto [it, inserted] = hash_to_index_.emplace(fn.agg_hash, idx);
	if (!inserted)
		throw std::logic_error("AggregateRegistry hash collision for " + std::string(fn.canonical_name));
	functions_.push_back(fn);
}

void
AggregateRegistry::RegisterBuiltins()
{
	auto make_builtin = [](const char *cname, const char *sql_name) {
		AggregateFunction fn{};
		fn.canonical_name = cname;
		fn.agg_hash = Fnv1a64(cname);
		fn.name = sql_name;
		fn.is_generic_callback = false;
		return fn;
	};

	RegisterFunction(make_builtin("agg.count_star", "count"));
	RegisterFunction(make_builtin("agg.count", "count"));
	RegisterFunction(make_builtin("agg.sum", "sum"));
	RegisterFunction(make_builtin("agg.avg", "avg"));
	RegisterFunction(make_builtin("agg.min", "min"));
	RegisterFunction(make_builtin("agg.max", "max"));
	RegisterFunction(make_builtin("agg.stddev_samp", "stddev_samp"));
	RegisterFunction(make_builtin("agg.stddev_pop", "stddev_pop"));
	RegisterFunction(make_builtin("agg.var_samp", "var_samp"));
	RegisterFunction(make_builtin("agg.var_pop", "var_pop"));
	RegisterFunction(make_builtin("agg.string_agg", "string_agg"));
	RegisterFunction(make_builtin("agg.array_agg", "array_agg"));
	RegisterFunction(make_builtin("agg.percentile_cont", "percentile_cont"));
	RegisterFunction(make_builtin("agg.percentile_disc", "percentile_disc"));
	RegisterFunction(make_builtin("agg.mode", "mode"));

	RegisterFunction(MakeFloatSumEntry<float>(
		"agg.sum.f32", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatSumEntry<double>(
		"agg.sum.f64", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatMinMaxEntry<float, false>(
		"agg.min.f32", "min", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatMinMaxEntry<double, false>(
		"agg.min.f64", "min", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatMinMaxEntry<float, true>(
		"agg.max.f32", "max", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatMinMaxEntry<double, true>(
		"agg.max.f64", "max", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));

	RegisterFunction(MakeFloatStatAggEntry<float, FloatStatKind::AVG>(
		"agg.avg.f32", "avg", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatStatAggEntry<double, FloatStatKind::AVG>(
		"agg.avg.f64", "avg", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatStatAggEntry<float, FloatStatKind::VAR_POP>(
		"agg.var_pop.f32", "var_pop", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatStatAggEntry<double, FloatStatKind::VAR_POP>(
		"agg.var_pop.f64", "var_pop", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatStatAggEntry<float, FloatStatKind::VAR_SAMP>(
		"agg.var_samp.f32", "var_samp", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatStatAggEntry<double, FloatStatKind::VAR_SAMP>(
		"agg.var_samp.f64", "var_samp", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatStatAggEntry<float, FloatStatKind::STDDEV_POP>(
		"agg.stddev_pop.f32", "stddev_pop", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatStatAggEntry<double, FloatStatKind::STDDEV_POP>(
		"agg.stddev_pop.f64", "stddev_pop", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));
	RegisterFunction(MakeFloatStatAggEntry<float, FloatStatKind::STDDEV_SAMP>(
		"agg.stddev_samp.f32", "stddev_samp", LogicalTypeId::REAL, PhysicalType::FLOAT32));
	RegisterFunction(MakeFloatStatAggEntry<double, FloatStatKind::STDDEV_SAMP>(
		"agg.stddev_samp.f64", "stddev_samp", LogicalTypeId::DOUBLE, PhysicalType::FLOAT64));

	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::COVAR_POP>("agg.covar_pop", "covar_pop"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::COVAR_SAMP>("agg.covar_samp", "covar_samp"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::CORR>("agg.corr", "corr"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_COUNT>("agg.regr_count", "regr_count"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_SXX>("agg.regr_sxx", "regr_sxx"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_SYY>("agg.regr_syy", "regr_syy"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_SXY>("agg.regr_sxy", "regr_sxy"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_AVGX>("agg.regr_avgx", "regr_avgx"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_AVGY>("agg.regr_avgy", "regr_avgy"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_R2>("agg.regr_r2", "regr_r2"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_SLOPE>("agg.regr_slope", "regr_slope"));
	RegisterFunction(MakeFloatRegrAggEntry<FloatRegrKind::REGR_INTERCEPT>("agg.regr_intercept", "regr_intercept"));

	{
		AggregateFunction fn{};
		fn.canonical_name = "agg.bool_and";
		fn.agg_hash = Fnv1a64(fn.canonical_name);
		fn.name = "bool_and";
		fn.arg_type_id = LogicalTypeId::BOOLEAN;
		fn.return_type_id = LogicalTypeId::BOOLEAN;
		fn.input_phys = PhysicalType::INT8;
		fn.output_phys = PhysicalType::INT8;
		fn.state_size = static_cast<uint16_t>(sizeof(BoolAggState));
		fn.state_align = 8;
		fn.is_generic_callback = true;
		fn.init_state = &BoolAggInit<true>;
		fn.update = &BoolAggUpdate<true>;
		fn.combine = &BoolAggCombine<true>;
		fn.finalize = &BoolAggFinalize;
		RegisterFunction(fn);
	}
	{
		AggregateFunction fn{};
		fn.canonical_name = "agg.bool_or";
		fn.agg_hash = Fnv1a64(fn.canonical_name);
		fn.name = "bool_or";
		fn.arg_type_id = LogicalTypeId::BOOLEAN;
		fn.return_type_id = LogicalTypeId::BOOLEAN;
		fn.input_phys = PhysicalType::INT8;
		fn.output_phys = PhysicalType::INT8;
		fn.state_size = static_cast<uint16_t>(sizeof(BoolAggState));
		fn.state_align = 8;
		fn.is_generic_callback = true;
		fn.init_state = &BoolAggInit<false>;
		fn.update = &BoolAggUpdate<false>;
		fn.combine = &BoolAggCombine<false>;
		fn.finalize = &BoolAggFinalize;
		RegisterFunction(fn);
	}

	RegisterFunction(MakeBitAggEntry<int16_t, BitAggKind::AND>(
		"agg.bit_and.i16", "bit_and", LogicalTypeId::SMALLINT, PhysicalType::INT16));
	RegisterFunction(MakeBitAggEntry<int32_t, BitAggKind::AND>(
		"agg.bit_and.i32", "bit_and", LogicalTypeId::INTEGER, PhysicalType::INT32));
	RegisterFunction(MakeBitAggEntry<int64_t, BitAggKind::AND>(
		"agg.bit_and.i64", "bit_and", LogicalTypeId::BIGINT, PhysicalType::INT64));

	RegisterFunction(MakeBitAggEntry<int16_t, BitAggKind::OR>(
		"agg.bit_or.i16", "bit_or", LogicalTypeId::SMALLINT, PhysicalType::INT16));
	RegisterFunction(MakeBitAggEntry<int32_t, BitAggKind::OR>(
		"agg.bit_or.i32", "bit_or", LogicalTypeId::INTEGER, PhysicalType::INT32));
	RegisterFunction(MakeBitAggEntry<int64_t, BitAggKind::OR>(
		"agg.bit_or.i64", "bit_or", LogicalTypeId::BIGINT, PhysicalType::INT64));

	RegisterFunction(MakeBitAggEntry<int16_t, BitAggKind::XOR>(
		"agg.bit_xor.i16", "bit_xor", LogicalTypeId::SMALLINT, PhysicalType::INT16));
	RegisterFunction(MakeBitAggEntry<int32_t, BitAggKind::XOR>(
		"agg.bit_xor.i32", "bit_xor", LogicalTypeId::INTEGER, PhysicalType::INT32));
	RegisterFunction(MakeBitAggEntry<int64_t, BitAggKind::XOR>(
		"agg.bit_xor.i64", "bit_xor", LogicalTypeId::BIGINT, PhysicalType::INT64));
}

BoundAggregateFunction
AggregateRegistry::Resolve(const std::string &name,
						   const std::vector<LogicalType> &arg_types,
						   bool is_star,
						   LogicalType return_type,
						   bool *found) const
{
	if (found != nullptr)
		*found = false;

	const std::string lower = ToLowerAscii(name);
	const char *target_canonical = nullptr;
	bool match_generic = false;

	if (lower == "count")
	{
		target_canonical = (is_star || arg_types.empty()) ? "agg.count_star" : "agg.count";
	}
	else if (lower == "sum" || lower == "avg" || lower == "min" || lower == "max")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::REAL)
			target_canonical = (lower == "sum") ? "agg.sum.f32" :
							   (lower == "avg") ? "agg.avg.f32" :
							   (lower == "min") ? "agg.min.f32" : "agg.max.f32";
		else if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::DOUBLE)
			target_canonical = (lower == "sum") ? "agg.sum.f64" :
							   (lower == "avg") ? "agg.avg.f64" :
							   (lower == "min") ? "agg.min.f64" : "agg.max.f64";
		else
			target_canonical = (lower == "sum") ? "agg.sum" :
							   (lower == "avg") ? "agg.avg" :
							   (lower == "min") ? "agg.min" : "agg.max";
	}
	else if (lower == "stddev_samp" || lower == "stddev")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::REAL)
			target_canonical = "agg.stddev_samp.f32";
		else if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::DOUBLE)
			target_canonical = "agg.stddev_samp.f64";
		else
			target_canonical = "agg.stddev_samp";
	}
	else if (lower == "stddev_pop")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::REAL)
			target_canonical = "agg.stddev_pop.f32";
		else if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::DOUBLE)
			target_canonical = "agg.stddev_pop.f64";
		else
			target_canonical = "agg.stddev_pop";
	}
	else if (lower == "var_samp" || lower == "variance")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::REAL)
			target_canonical = "agg.var_samp.f32";
		else if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::DOUBLE)
			target_canonical = "agg.var_samp.f64";
		else
			target_canonical = "agg.var_samp";
	}
	else if (lower == "var_pop")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::REAL)
			target_canonical = "agg.var_pop.f32";
		else if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::DOUBLE)
			target_canonical = "agg.var_pop.f64";
		else
			target_canonical = "agg.var_pop";
	}
	else if (lower == "corr" || lower == "covar_pop" || lower == "covar_samp" ||
			 lower == "regr_count" || lower == "regr_sxx" || lower == "regr_syy" ||
			 lower == "regr_sxy" || lower == "regr_avgx" || lower == "regr_avgy" ||
			 lower == "regr_r2" || lower == "regr_slope" || lower == "regr_intercept")
	{
		if (arg_types.size() == 2 &&
			arg_types[0].id == LogicalTypeId::DOUBLE &&
			arg_types[1].id == LogicalTypeId::DOUBLE)
		{
			if (lower == "corr") target_canonical = "agg.corr";
			else if (lower == "covar_pop") target_canonical = "agg.covar_pop";
			else if (lower == "covar_samp") target_canonical = "agg.covar_samp";
			else if (lower == "regr_count") target_canonical = "agg.regr_count";
			else if (lower == "regr_sxx") target_canonical = "agg.regr_sxx";
			else if (lower == "regr_syy") target_canonical = "agg.regr_syy";
			else if (lower == "regr_sxy") target_canonical = "agg.regr_sxy";
			else if (lower == "regr_avgx") target_canonical = "agg.regr_avgx";
			else if (lower == "regr_avgy") target_canonical = "agg.regr_avgy";
			else if (lower == "regr_r2") target_canonical = "agg.regr_r2";
			else if (lower == "regr_slope") target_canonical = "agg.regr_slope";
			else target_canonical = "agg.regr_intercept";
		}
	}
	else if (lower == "string_agg")
	{
		if (arg_types.size() == 2)
			target_canonical = "agg.string_agg";
	}
	else if (lower == "array_agg")
	{
		if (arg_types.size() == 1)
			target_canonical = "agg.array_agg";
	}
	else if (lower == "percentile_cont")
	{
		if (arg_types.size() == 1)
			target_canonical = "agg.percentile_cont";
	}
	else if (lower == "percentile_disc")
	{
		if (arg_types.size() == 1)
			target_canonical = "agg.percentile_disc";
	}
	else if (lower == "mode")
	{
		if (arg_types.size() == 1)
			target_canonical = "agg.mode";
	}
	else if (lower == "bool_and" || lower == "every")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::BOOLEAN)
		{
			target_canonical = "agg.bool_and";
			match_generic = true;
		}
	}
	else if (lower == "bool_or")
	{
		if (arg_types.size() == 1 && arg_types[0].id == LogicalTypeId::BOOLEAN)
		{
			target_canonical = "agg.bool_or";
			match_generic = true;
		}
	}
	else if (lower == "bit_and" || lower == "bit_or" || lower == "bit_xor")
	{
		if (arg_types.size() == 1)
		{
			const LogicalTypeId arg_id = arg_types[0].id;
			const char *suffix = nullptr;
			if (arg_id == LogicalTypeId::SMALLINT) suffix = ".i16";
			else if (arg_id == LogicalTypeId::INTEGER) suffix = ".i32";
			else if (arg_id == LogicalTypeId::BIGINT) suffix = ".i64";
			if (suffix != nullptr)
			{
				const std::string cname = "agg." + lower + suffix;
				const AggregateFunction *fn = ResolveByHash(Fnv1a64(cname));
				if (fn != nullptr)
				{
					if (found != nullptr)
						*found = true;
					return BoundAggregateFunction{
						fn->canonical_name,
						fn->agg_hash,
						return_type,
						fn->state_size,
						fn->state_align,
						fn->is_generic_callback,
						fn->num_args};
				}
			}
		}
		return BoundAggregateFunction{};
	}

	if (target_canonical == nullptr)
		return BoundAggregateFunction{};

	const AggregateFunction *fn = ResolveByHash(Fnv1a64(target_canonical));
	if (fn == nullptr)
		return BoundAggregateFunction{};
	(void) match_generic;

	if (found != nullptr)
		*found = true;
	return BoundAggregateFunction{
		fn->canonical_name,
		fn->agg_hash,
		return_type,
		fn->state_size,
		fn->state_align,
		fn->is_generic_callback,
		fn->num_args};
}

const AggregateFunction *
AggregateRegistry::ResolveByHash(uint64_t agg_hash) const noexcept
{
	if (agg_hash == 0)
		return nullptr;
	auto it = hash_to_index_.find(agg_hash);
	if (it == hash_to_index_.end() || it->second >= functions_.size())
		return nullptr;
	return &functions_[it->second];
}

}  // namespace yaap::core
