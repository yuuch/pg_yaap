#pragma once

#include "expression/expression.hpp"
#include "functions/window_function.hpp"
#include "types/decimal.hpp"
#include "types/window_range_offset.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

enum class LogicalOperatorType {
	LOGICAL_GET,
	LOGICAL_FILTER,
	LOGICAL_PROJECTION,
	LOGICAL_AGGREGATE_AND_GROUP_BY,
	LOGICAL_DISTINCT,
	LOGICAL_SET_OPERATION,
	LOGICAL_CROSS_PRODUCT,
	LOGICAL_COMPARISON_JOIN,
	LOGICAL_DEPENDENT_JOIN,
	LOGICAL_DELIM_JOIN,
	LOGICAL_DELIM_GET,
	LOGICAL_MATERIALIZED_CTE,
	LOGICAL_RECURSIVE_CTE,
	LOGICAL_CTE_REF,
	LOGICAL_ORDER,
	LOGICAL_WINDOW,
	LOGICAL_LIMIT,
	LOGICAL_EXPAND_ROWS,
	LOGICAL_DUMMY,
	LOGICAL_VALUES
};

enum class JoinType : int {
	INNER = 0,
	LEFT = 1,
	FULL = 2,
	RIGHT = 3,
	SEMI = 4,
	ANTI = 5,
	MARK = 6,
	SINGLE = 7,
};

inline constexpr int JOIN_INNER = static_cast<int>(JoinType::INNER);
inline constexpr int JOIN_LEFT = static_cast<int>(JoinType::LEFT);
inline constexpr int JOIN_FULL = static_cast<int>(JoinType::FULL);
inline constexpr int JOIN_RIGHT = static_cast<int>(JoinType::RIGHT);
inline constexpr int JOIN_SEMI = static_cast<int>(JoinType::SEMI);
inline constexpr int JOIN_ANTI = static_cast<int>(JoinType::ANTI);
inline constexpr int JOIN_MARK = static_cast<int>(JoinType::MARK);
inline constexpr int JOIN_SINGLE = static_cast<int>(JoinType::SINGLE);

inline bool
IsOuterJoinType(int join_type)
{
	return join_type == JOIN_LEFT || join_type == JOIN_RIGHT || join_type == JOIN_FULL;
}

inline bool
IsSemiOrAntiJoinType(int join_type)
{
	return join_type == JOIN_SEMI || join_type == JOIN_ANTI;
}

enum class SetOperationType : int {
	UNION = 0,
};

class LogicalOperator {
public:
	LogicalOperatorType type;
	size_t estimated_cardinality = 0;
	std::vector<std::unique_ptr<LogicalOperator>> children;
	virtual ~LogicalOperator() = default;

protected:
	explicit LogicalOperator(LogicalOperatorType type) : type(type) {}
};

class LogicalFilter : public LogicalOperator {
public:
	std::vector<std::unique_ptr<Expression>> expressions;
	LogicalFilter() : LogicalOperator(LogicalOperatorType::LOGICAL_FILTER) {}
};

/*
 * Side-effect and evaluation-barrier contract shared by LogicalProjection and
 * PhysicalProjection.
 */
struct ProjectionGuardSpec {
	bool preserve_throwing_expressions = false;
	bool is_onetime_gate = false;
	std::set<size_t> pinned_expression_indices;

	bool BlocksFilterPushdown() const noexcept {
		return preserve_throwing_expressions && is_onetime_gate;
	}

	bool IsPinned(size_t idx) const noexcept {
		return pinned_expression_indices.count(idx) > 0;
	}
};

class LogicalProjection : public LogicalOperator {
public:
	TableIndex table_index;
	std::vector<std::unique_ptr<Expression>> expressions;
	std::vector<std::string> output_names;
	std::vector<std::string> output_semantic_keys;
	ProjectionGuardSpec guards;
	explicit LogicalProjection(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_PROJECTION), table_index(table_index) {}
};

class LogicalAggregate : public LogicalOperator {
public:
	TableIndex group_index;
	TableIndex aggregate_index;
	std::vector<std::unique_ptr<Expression>> groups;
	std::vector<std::unique_ptr<Expression>> expressions;
	std::vector<std::string> group_names;
	std::vector<std::string> aggregate_names;
	std::vector<std::string> raw_group_keys;
	std::vector<std::string> raw_aggregate_keys;
	LogicalAggregate(TableIndex group_index, TableIndex aggregate_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY),
		  group_index(group_index),
		  aggregate_index(aggregate_index) {}
};

class LogicalDistinct : public LogicalOperator {
public:
	std::vector<std::unique_ptr<Expression>> expressions;
	LogicalDistinct() : LogicalOperator(LogicalOperatorType::LOGICAL_DISTINCT) {}
};

class LogicalSetOperation : public LogicalOperator {
public:
	TableIndex table_index;
	SetOperationType setop_type;
	bool all = false;
	std::vector<std::string> output_names;
	std::vector<core::LogicalType> output_types;
	std::vector<std::string> output_semantic_keys;

	LogicalSetOperation(TableIndex table_index, SetOperationType setop_type, bool all)
		: LogicalOperator(LogicalOperatorType::LOGICAL_SET_OPERATION),
		  table_index(table_index),
		  setop_type(setop_type),
		  all(all) {}
};

class LogicalComparisonJoin : public LogicalOperator {
public:
	int join_type;
	bool dependent = false;
	std::optional<TableIndex> mark_index;
	bool convert_mark_to_semi = true;
	bool invert_result = false;
	bool null_aware_mark = false;
	bool null_keys_match = false;
	std::vector<std::unique_ptr<Expression>> conditions;
	explicit LogicalComparisonJoin(int type)
		: LogicalOperator(LogicalOperatorType::LOGICAL_COMPARISON_JOIN), join_type(type) {}
};

class LogicalDependentJoin : public LogicalComparisonJoin {
public:
	std::vector<ColumnBinding> correlated_columns;
	bool any_join = false;
	bool has_branch_guard = false;

	explicit LogicalDependentJoin(int type) : LogicalComparisonJoin(type)
	{
		this->type = LogicalOperatorType::LOGICAL_DEPENDENT_JOIN;
	}
};

/*
 * Single predicate for whether a logical dependent/delim join requires delim
 * lowering in the physical plan generator.
 */
inline bool
LogicalJoinRequiresDelim(const LogicalDependentJoin &op) noexcept
{
	return (op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) ||
		   (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
			(op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI || op.join_type == JOIN_SINGLE));
}

/*
 * Single transition helper keeping (type, dependent, correlated_columns)
 * consistent when finalizing decorrelation.
 */
inline void
FinalizeDecorrelatedJoinState(LogicalComparisonJoin *join,
                              LogicalDependentJoin *dependent_join,
                              bool keep_delim_join)
{
	join->dependent = false;
	if (join->type != LogicalOperatorType::LOGICAL_DEPENDENT_JOIN &&
		join->type != LogicalOperatorType::LOGICAL_DELIM_JOIN) {
		return;
	}
	const bool must_stay_delim =
		(join->join_type == JOIN_MARK ||
		 join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI ||
		 join->join_type == JOIN_SINGLE);
	const bool has_delim =
		dependent_join != nullptr &&
		!dependent_join->correlated_columns.empty();
	if (keep_delim_join && (must_stay_delim || has_delim)) {
		join->type = LogicalOperatorType::LOGICAL_DELIM_JOIN;
		return;
	}
	join->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
	if (dependent_join != nullptr) {
		dependent_join->correlated_columns.clear();
	}
}

class OrderByNode {
public:
	std::unique_ptr<Expression> expression;
	bool ascending = true;
	bool nulls_first = false;
};

class LogicalOrder : public LogicalOperator {
public:
	std::vector<OrderByNode> orders;
	LogicalOrder() : LogicalOperator(LogicalOperatorType::LOGICAL_ORDER) {}
};

enum class WindowFrameMode : uint8_t {
	RANGE = 0,
	ROWS = 1,
	GROUPS = 2,
};

enum class WindowFrameBound : uint8_t {
	UNBOUNDED_PRECEDING = 0,
	OFFSET_PRECEDING = 1,
	CURRENT_ROW = 2,
	OFFSET_FOLLOWING = 3,
	UNBOUNDED_FOLLOWING = 4,
};

enum class WindowFrameExclude : uint8_t {
	NO_OTHERS = 0,
	CURRENT_ROW = 1,
	GROUP = 2,
	TIES = 3,
};

using core::WindowRangeOffset;
using core::WindowRangeOffsetKind;

struct WindowExprNode {
	std::string function_name;
	WindowFunctionKind kind = WindowFunctionKind::UNKNOWN;
	core::LogicalType return_type = core::LogicalType::Invalid();
	std::string output_name;
	std::vector<std::unique_ptr<Expression>> args;
	std::vector<std::string> raw_arg_keys;
	std::unique_ptr<Expression> filter_expr;
	std::string raw_filter_key;
	WindowFrameMode frame_mode = WindowFrameMode::RANGE;
	WindowFrameBound frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
	WindowFrameBound frame_end = WindowFrameBound::CURRENT_ROW;
	WindowFrameExclude frame_exclude = WindowFrameExclude::NO_OTHERS;
	int64_t start_offset = 0;
	int64_t end_offset = 0;
	WindowRangeOffset start_range_offset{};
	WindowRangeOffset end_range_offset{};
};

class LogicalWindow : public LogicalOperator {
public:
	TableIndex table_index;
	uint32_t winref = 0;
	std::vector<std::string> function_names;
	std::vector<std::string> output_names;
	std::vector<WindowExprNode> window_exprs;
	std::vector<std::unique_ptr<Expression>> partitions;
	std::vector<OrderByNode> orders;
	uint64_t rank_limit = 0;

	explicit LogicalWindow(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_WINDOW), table_index(table_index) {}
};

class LogicalLimit : public LogicalOperator {
public:
	std::unique_ptr<Expression> limit_count;
	std::unique_ptr<Expression> limit_offset;
	/* SQL `FETCH FIRST n ROWS WITH TIES`: after the first n rows (per the
	 * ORDER BY below the limit) every peer of the n-th row is also returned. */
	bool limit_with_ties = false;

	LogicalLimit() : LogicalOperator(LogicalOperatorType::LOGICAL_LIMIT) {}
};

class LogicalExpandRows : public LogicalOperator {
public:
	std::unique_ptr<Expression> repeat_count;

	LogicalExpandRows() : LogicalOperator(LogicalOperatorType::LOGICAL_EXPAND_ROWS) {}
};

class LogicalCrossProduct : public LogicalOperator {
public:
	LogicalCrossProduct() : LogicalOperator(LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {}
};

class LogicalDelimGet : public LogicalOperator {
public:
	TableIndex table_index;
	std::vector<ColumnBinding> correlated_columns;
	std::vector<ColumnBinding> outer_bindings;
	std::vector<std::string> output_names;
	std::vector<core::LogicalType> output_types;

	explicit LogicalDelimGet(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_DELIM_GET), table_index(table_index) {}
};

class LogicalMaterializedCTE : public LogicalOperator {
public:
	TableIndex table_index;
	std::string cte_name;
	std::vector<ColumnBinding> output_bindings;
	std::vector<std::string> output_names;

	LogicalMaterializedCTE(TableIndex table_index, std::string cte_name)
		: LogicalOperator(LogicalOperatorType::LOGICAL_MATERIALIZED_CTE),
		  table_index(table_index),
		  cte_name(std::move(cte_name)) {}
};

class LogicalRecursiveCTE : public LogicalOperator {
public:
	TableIndex table_index;
	TableIndex working_table_index;
	std::string cte_name;
	bool union_all = true;
	std::vector<ColumnBinding> output_bindings;
	std::vector<ColumnBinding> recursive_output_bindings;
	std::vector<std::string> output_names;
	std::vector<core::LogicalType> output_types;

	LogicalRecursiveCTE(TableIndex table_index, TableIndex working_table_index,
	                    std::string cte_name, bool union_all)
		: LogicalOperator(LogicalOperatorType::LOGICAL_RECURSIVE_CTE),
		  table_index(table_index),
		  working_table_index(working_table_index),
		  cte_name(std::move(cte_name)),
		  union_all(union_all) {}
};

class LogicalCTERef : public LogicalOperator {
public:
	TableIndex table_index;
	TableIndex cte_index;
	std::string cte_name;
	std::vector<std::string> output_names;
	std::vector<ColumnTypeInfo> output_types;

	LogicalCTERef(TableIndex table_index, TableIndex cte_index, std::string cte_name)
		: LogicalOperator(LogicalOperatorType::LOGICAL_CTE_REF),
		  table_index(table_index),
		  cte_index(cte_index),
		  cte_name(std::move(cte_name)) {}
};

class LogicalDummyScan : public LogicalOperator {
public:
	TableIndex table_index;

	explicit LogicalDummyScan(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_DUMMY),
		  table_index(table_index) {
		estimated_cardinality = 1;
	}
};

class LogicalValues : public LogicalOperator {
public:
	TableIndex table_index;
	std::vector<std::string> output_names;
	std::vector<ColumnTypeInfo> output_types;
	std::vector<ProjectionIndex> projected_columns;
	std::vector<std::vector<std::unique_ptr<Expression>>> rows;

	explicit LogicalValues(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_VALUES),
		  table_index(table_index) {}
};

struct PartitionLeafSpec {
	unsigned int relid = 0;
	std::vector<int16_t> parent_to_leaf_attno; /* 0-based parent attidx -> 1-based leaf attnum (0 if dropped/virtual) */
	size_t estimated_cardinality = 0;
};

enum class TableSampleMethod : uint8_t {
	NONE = 0,
	SYSTEM = 1,
	BERNOULLI = 2,
};

struct TableSampleSpec {
	TableSampleMethod method = TableSampleMethod::NONE;
	double sample_percent = 100.0;
	uint64_t sample_cutoff = 0;
	uint32_t repeat_seed = 0;
	bool has_repeat_seed = false;
};

class LogicalGet : public LogicalOperator {
public:
	TableIndex table_index;
	unsigned int relid = 0;
	std::string table_name;
	std::vector<std::string> output_names;
	std::vector<ColumnTypeInfo> output_types;
	std::vector<ProjectionIndex> projected_columns;
	std::vector<std::unique_ptr<Expression>> filters;
	bool is_partitioned = false;
	std::vector<PartitionLeafSpec> partitions;
	TableSampleSpec tablesample;
	/*
	 * Unfiltered, unsampled base relation/partition row count seeded at bind
	 * time. Distinct from LogicalOperator::estimated_cardinality, which holds
	 * the post-filter, post-TABLESAMPLE output cardinality estimate.
	 */
	size_t base_cardinality = 0;

	void SetBaseCardinality(size_t rows) noexcept
	{
		base_cardinality = rows;
		estimated_cardinality = rows;
	}

	LogicalGet(TableIndex table_index, unsigned int relid, std::string table_name)
		: LogicalOperator(LogicalOperatorType::LOGICAL_GET),
		  table_index(table_index),
		  relid(relid),
		  table_name(std::move(table_name)) {}
};

class BoundSubqueryExpression : public Expression {
public:
	int sublink_type;
	std::string sublink_name;
	std::string subplan_semantic_key;
	std::unique_ptr<LogicalOperator> subquery_plan;
	std::vector<std::unique_ptr<Expression>> children;

	BoundSubqueryExpression(int sublink_type, std::string sublink_name)
		: Expression(ExpressionType::BOUND_SUBQUERY),
		  sublink_type(sublink_type),
		  sublink_name(std::move(sublink_name)) {}

	std::unique_ptr<Expression> Copy() const override
	{
		if (subquery_plan != nullptr)
		{
			throw InternalPlanInvariantException(
				"BoundSubqueryExpression::Copy() cannot clone a live subquery_plan");
		}
		auto copy = std::make_unique<BoundSubqueryExpression>(sublink_type, sublink_name);
		copy->return_type = return_type;
		copy->subplan_semantic_key = subplan_semantic_key;
		copy->children.reserve(children.size());
		for (const auto &ch : children)
			copy->children.push_back(ch ? ch->Copy() : nullptr);
		return copy;
	}

	bool Equals(const Expression &other) const override
	{
		if (other.type != ExpressionType::BOUND_SUBQUERY)
			return false;
		const auto &o = static_cast<const BoundSubqueryExpression &>(other);
		if (sublink_type != o.sublink_type ||
			sublink_name != o.sublink_name ||
			!return_type.ExactEquals(o.return_type) ||
			subquery_plan.get() != o.subquery_plan.get() ||
			children.size() != o.children.size())
			return false;
		for (size_t i = 0; i < children.size(); ++i)
		{
			if ((children[i] == nullptr) != (o.children[i] == nullptr))
				return false;
			if (children[i] && !children[i]->Equals(*o.children[i]))
				return false;
		}
		return true;
	}

	uint64_t Hash() const override
	{
		uint64_t h = 14695981039346656037ULL;
		auto mix = [&](uint64_t v) noexcept {
			h ^= v;
			h *= 1099511628211ULL;
		};
		mix(static_cast<uint64_t>(ExpressionType::BOUND_SUBQUERY));
		mix(static_cast<uint64_t>(sublink_type));
		for (unsigned char c : sublink_name)
			mix(static_cast<uint64_t>(c));
		mix(reinterpret_cast<uintptr_t>(subquery_plan.get()));
		mix(static_cast<uint64_t>(children.size()));
		for (const auto &ch : children)
			mix(ch ? ch->Hash() : 0ULL);
		return h;
	}
};

}  // namespace yaap
