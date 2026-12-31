#pragma once

#include "functions/function_signature.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace yaap::core {

using AggInitFn = void (*)(uint8_t *state) noexcept;
using AggUpdateFn = void (*)(uint8_t *state, const void *input_value, bool is_null) noexcept;
using AggUpdate2Fn = void (*)(uint8_t *state,
							  const void *input1, bool is_null1,
							  const void *input2, bool is_null2) noexcept;
using AggCombineFn = void (*)(uint8_t *dst_state, const uint8_t *src_state) noexcept;
using AggFinalizeFn = bool (*)(const uint8_t *state, void *out_value) noexcept;
using AggHasOverflowFn = bool (*)(const uint8_t *state) noexcept;

struct AggregateFunction {
	const char *canonical_name = nullptr;
	uint64_t agg_hash = 0;
	const char *name = nullptr;
	LogicalTypeId arg_type_id = LogicalTypeId::INVALID;
	LogicalTypeId arg2_type_id = LogicalTypeId::INVALID;
	LogicalTypeId return_type_id = LogicalTypeId::INVALID;
	PhysicalType input_phys = PhysicalType::INVALID;
	PhysicalType input2_phys = PhysicalType::INVALID;
	PhysicalType output_phys = PhysicalType::INVALID;
	uint8_t num_args = 1;
	uint16_t state_size = 0;
	uint16_t state_align = 8;
	bool is_generic_callback = false;
	AggInitFn init_state = nullptr;
	AggUpdateFn update = nullptr;
	AggUpdate2Fn update2 = nullptr;
	AggCombineFn combine = nullptr;
	AggFinalizeFn finalize = nullptr;
	AggHasOverflowFn has_overflow = nullptr;
};

struct BoundAggregateFunction {
	std::string canonical_name;
	uint64_t agg_hash = 0;
	LogicalType return_type = LogicalType::Invalid();
	uint16_t state_size = 0;
	uint16_t state_align = 8;
	bool is_generic_callback = false;
	uint8_t num_args = 1;

	bool IsValid() const noexcept { return agg_hash != 0 && !canonical_name.empty(); }
	bool IsCountStar() const noexcept { return canonical_name == "agg.count_star"; }
	bool IsCount() const noexcept { return canonical_name == "agg.count"; }
	bool IsRegrCount() const noexcept { return canonical_name == "agg.regr_count"; }
	bool IsSum() const noexcept { return canonical_name == "agg.sum"; }
	bool IsAvg() const noexcept { return canonical_name == "agg.avg"; }
	bool IsMin() const noexcept { return canonical_name == "agg.min"; }
	bool IsMax() const noexcept { return canonical_name == "agg.max"; }
	bool IsStddevSamp() const noexcept { return canonical_name == "agg.stddev_samp"; }
	bool IsStddevPop() const noexcept { return canonical_name == "agg.stddev_pop"; }
	bool IsVarSamp() const noexcept { return canonical_name == "agg.var_samp"; }
	bool IsVarPop() const noexcept { return canonical_name == "agg.var_pop"; }
	bool IsStringAgg() const noexcept { return canonical_name == "agg.string_agg"; }
	bool IsArrayAgg() const noexcept { return canonical_name == "agg.array_agg"; }
	bool IsPercentileCont() const noexcept { return canonical_name == "agg.percentile_cont"; }
	bool IsPercentileDisc() const noexcept { return canonical_name == "agg.percentile_disc"; }
	bool IsMode() const noexcept { return canonical_name == "agg.mode"; }
	bool IsBoolAnd() const noexcept { return canonical_name == "agg.bool_and"; }
	bool IsBoolOr() const noexcept { return canonical_name == "agg.bool_or"; }
	bool IsBitwise() const noexcept
	{
		return canonical_name.compare(0, 12, "agg.bit_and.") == 0 ||
			   canonical_name.compare(0, 11, "agg.bit_or.") == 0 ||
			   canonical_name.compare(0, 12, "agg.bit_xor.") == 0;
	}
	bool IsFloatMinMax() const noexcept
	{
		return canonical_name == "agg.min.f32" ||
			   canonical_name == "agg.min.f64" ||
			   canonical_name == "agg.max.f32" ||
			   canonical_name == "agg.max.f64";
	}

	bool Equals(const BoundAggregateFunction &other) const noexcept
	{
		return agg_hash == other.agg_hash &&
			   canonical_name == other.canonical_name &&
			   state_size == other.state_size &&
			   state_align == other.state_align &&
			   is_generic_callback == other.is_generic_callback &&
			   num_args == other.num_args &&
			   return_type.ExactEquals(other.return_type);
	}

	uint64_t Hash() const noexcept
	{
		uint64_t h = agg_hash != 0 ? agg_hash : 14695981039346656037ULL;
		h ^= static_cast<uint64_t>(state_size) |
			 (static_cast<uint64_t>(state_align) << 16) |
			 (static_cast<uint64_t>(is_generic_callback ? 1 : 0) << 32) |
			 (static_cast<uint64_t>(num_args) << 40);
		h *= 1099511628211ULL;
		h ^= static_cast<uint64_t>(return_type.id) ^
			 (static_cast<uint64_t>(return_type.scale) << 8) ^
			 (static_cast<uint64_t>(return_type.precision) << 16) ^
			 (static_cast<uint64_t>(return_type.flags) << 24) ^
			 (static_cast<uint64_t>(return_type.collation_tag) << 32);
		h *= 1099511628211ULL;
		return h;
	}
};

class AggregateRegistry {
public:
	static const AggregateRegistry &Instance();

	BoundAggregateFunction Resolve(const std::string &name,
								   const std::vector<LogicalType> &arg_types,
								   bool is_star,
								   LogicalType return_type,
								   bool *found = nullptr) const;

	const AggregateFunction *ResolveByHash(uint64_t agg_hash) const noexcept;

	size_t EntryCount() const noexcept { return functions_.size(); }

private:
	AggregateRegistry();
	void RegisterBuiltins();
	void RegisterFunction(AggregateFunction fn);

	std::vector<AggregateFunction> functions_;
	std::unordered_map<uint64_t, size_t> hash_to_index_;
};

}  // namespace yaap::core
