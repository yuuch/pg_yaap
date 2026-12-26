#pragma once

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/stats_provider.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace yaap {

struct UniqueKeyInfo {
	std::vector<ColumnBindingKey> columns;
	size_t domain_cardinality = 0;
};

enum class AggregateOutputKind : uint8_t {
	NO_STATS       = 0,
	OTHER          = 1,
	COUNT_EXPR     = 2,
	COUNT_STAR     = 3,
	COUNT_DISTINCT = 4,
};

struct AggregateOutputStats {
	AggregateOutputKind kind = AggregateOutputKind::NO_STATS;
	size_t input_cardinality = 0;
	size_t effective_input_cardinality = 0;
	size_t group_cardinality = 0;

	bool HasStats() const noexcept { return kind != AggregateOutputKind::NO_STATS; }
	bool IsCountLike() const noexcept
	{
		return kind == AggregateOutputKind::COUNT_EXPR ||
		       kind == AggregateOutputKind::COUNT_STAR ||
		       kind == AggregateOutputKind::COUNT_DISTINCT;
	}
	bool IsCountStar() const noexcept { return kind == AggregateOutputKind::COUNT_STAR; }
	bool IsCountDistinct() const noexcept { return kind == AggregateOutputKind::COUNT_DISTINCT; }
};

}  // namespace yaap
