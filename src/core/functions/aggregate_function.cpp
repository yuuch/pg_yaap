#include "functions/aggregate_function.hpp"

#include <cctype>
#include <cstring>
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
	else if (lower == "sum")
	{
		target_canonical = "agg.sum";
	}
	else if (lower == "avg")
	{
		target_canonical = "agg.avg";
	}
	else if (lower == "min")
	{
		target_canonical = "agg.min";
	}
	else if (lower == "max")
	{
		target_canonical = "agg.max";
	}
	else if (lower == "stddev_samp" || lower == "stddev")
	{
		target_canonical = "agg.stddev_samp";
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
						fn->is_generic_callback};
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
		fn->is_generic_callback};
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
