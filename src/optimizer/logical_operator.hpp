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
	INTERSECT = 1,
	EXCEPT = 2,
};

class LogicalOperator {
public:
	const LogicalOperatorType type;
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

class LogicalProjection : public LogicalOperator {
public:
	TableIndex table_index;
	std::vector<std::unique_ptr<Expression>> expressions;
	std::vector<std::string> output_names;
	explicit LogicalProjection(TableIndex table_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_PROJECTION), table_index(table_index) {}
};

class OrderByNode {
public:
	std::unique_ptr<Expression> expression;
	bool ascending = true;
	bool nulls_first = false;
};

class LogicalAggregate : public LogicalOperator {
public:
	TableIndex group_index;
	TableIndex aggregate_index;
	TableIndex grouping_func_index{0};
	std::vector<std::unique_ptr<Expression>> groups;
	std::vector<std::unique_ptr<Expression>> expressions;
	std::vector<std::string> group_names;
	std::vector<std::string> aggregate_names;
	std::vector<std::set<size_t>> grouping_sets;
	std::vector<std::vector<size_t>> grouping_functions;
	LogicalAggregate(TableIndex group_index, TableIndex aggregate_index)
		: LogicalOperator(LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY),
		  group_index(group_index),
		  aggregate_index(aggregate_index) {}
};

class LogicalDistinct : public LogicalOperator {
public:
	bool is_distinct_on = false;
	std::vector<std::unique_ptr<Expression>> expressions;
	std::vector<OrderByNode> distinct_on_orders;
	LogicalDistinct() : LogicalOperator(LogicalOperatorType::LOGICAL_DISTINCT) {}
};

class LogicalSetOperation : public LogicalOperator {
public:
	TableIndex table_index;
	SetOperationType setop_type;
	bool all = false;
	std::vector<std::string> output_names;
	std::vector<core::LogicalType> output_types;

	LogicalSetOperation(TableIndex table_index, SetOperationType setop_type, bool all)
		: LogicalOperator(LogicalOperatorType::LOGICAL_SET_OPERATION),
		  table_index(table_index),
		  setop_type(setop_type),
		  all(all) {}
};

enum class CorrelationMode : uint8_t {
	NONE = 0,
	DEPENDENT = 1,
	DELIM = 2,
};

class LogicalComparisonJoin : public LogicalOperator {
public:
	int join_type;
	CorrelationMode correlation_mode = CorrelationMode::NONE;
	std::optional<TableIndex> mark_index;
	bool convert_mark_to_semi = true;
	bool invert_result = false;
	bool null_aware_mark = false;
	bool null_keys_match = false;
	std::vector<std::unique_ptr<Expression>> conditions;
	std::vector<ColumnBinding> correlated_columns;
	bool any_join = false;
	bool has_branch_guard = false;

	explicit LogicalComparisonJoin(int type, CorrelationMode mode = CorrelationMode::NONE)
		: LogicalOperator(LogicalOperatorType::LOGICAL_COMPARISON_JOIN),
		  join_type(type),
		  correlation_mode(mode) {}

	bool IsDependent() const noexcept { return correlation_mode == CorrelationMode::DEPENDENT; }
	bool IsDelim() const noexcept { return correlation_mode == CorrelationMode::DELIM; }
	bool IsCorrelated() const noexcept { return correlation_mode != CorrelationMode::NONE; }
};

/*
 * Single predicate for whether a logical correlated/delim join requires delim
 * lowering in the physical plan generator.
 */
inline bool
LogicalJoinRequiresDelim(const LogicalComparisonJoin &op) noexcept
{
	return op.IsDelim() ||
		   (op.IsDependent() &&
			(op.join_type == JOIN_SEMI || op.join_type == JOIN_ANTI || op.join_type == JOIN_SINGLE));
}

/*
 * Single transition helper keeping (correlation_mode, correlated_columns)
 * consistent when finalizing decorrelation.
 */
inline void
FinalizeDecorrelatedJoinState(LogicalComparisonJoin *join,
                              bool keep_delim_join)
{
	if (!join->IsCorrelated()) {
		return;
	}
	const bool must_stay_delim =
		(join->join_type == JOIN_MARK ||
		 join->join_type == JOIN_SEMI ||
		 join->join_type == JOIN_ANTI ||
		 join->join_type == JOIN_SINGLE);
	const bool has_delim = !join->correlated_columns.empty();
	if (keep_delim_join && (must_stay_delim || has_delim)) {
		join->correlation_mode = CorrelationMode::DELIM;
		return;
	}
	join->correlation_mode = CorrelationMode::NONE;
	join->correlated_columns.clear();
}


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
	std::unique_ptr<Expression> filter_expr;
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

enum class SubqueryKind : uint8_t {
	EXISTS = 0,
	ALL = 1,
	ANY = 2,
	ROWCOMPARE = 3,
	SCALAR = 4,
	MULTIEXPR = 5,
	ARRAY = 6,
};

inline const char *
SubqueryKindName(SubqueryKind kind) noexcept
{
	switch (kind)
	{
		case SubqueryKind::EXISTS:     return "exists";
		case SubqueryKind::ALL:        return "all";
		case SubqueryKind::ANY:        return "any";
		case SubqueryKind::ROWCOMPARE: return "rowcompare";
		case SubqueryKind::SCALAR:     return "scalar";
		case SubqueryKind::MULTIEXPR:  return "multiexpr";
		case SubqueryKind::ARRAY:      return "array";
	}
	return "unknown";
}

class BoundSubqueryExpression : public Expression {
public:
	SubqueryKind subquery_kind;
	std::string subplan_semantic_key;
	std::unique_ptr<LogicalOperator> subquery_plan;
	std::vector<ColumnBinding> inner_output_bindings;
	std::vector<std::unique_ptr<Expression>> children;
	std::unique_ptr<BoundConstantExpression> empty_array_const;

	explicit BoundSubqueryExpression(SubqueryKind subquery_kind)
		: Expression(ExpressionType::BOUND_SUBQUERY),
		  subquery_kind(subquery_kind) {}

	const char *KindName() const noexcept { return SubqueryKindName(subquery_kind); }

	std::unique_ptr<Expression> Copy() const override
	{
		if (subquery_plan != nullptr)
		{
			throw InternalPlanInvariantException(
				"BoundSubqueryExpression::Copy() cannot clone a live subquery_plan");
		}
		auto copy = std::make_unique<BoundSubqueryExpression>(subquery_kind);
		copy->return_type = return_type;
		copy->subplan_semantic_key = subplan_semantic_key;
		copy->inner_output_bindings = inner_output_bindings;
		if (empty_array_const != nullptr)
			copy->empty_array_const = empty_array_const->Clone();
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
		const bool plan_eq =
			(!subplan_semantic_key.empty() && !o.subplan_semantic_key.empty())
				? (subplan_semantic_key == o.subplan_semantic_key)
				: (subquery_plan.get() == o.subquery_plan.get());
		if (subquery_kind != o.subquery_kind ||
			!return_type.ExactEquals(o.return_type) ||
			!plan_eq ||
			inner_output_bindings.size() != o.inner_output_bindings.size() ||
			(empty_array_const == nullptr) != (o.empty_array_const == nullptr) ||
			(empty_array_const && !empty_array_const->Equals(*o.empty_array_const)) ||
			children.size() != o.children.size())
			return false;
		std::vector<std::pair<ColumnBinding, ColumnBinding>> col_pairs;
		col_pairs.reserve(inner_output_bindings.size());
		for (size_t i = 0; i < inner_output_bindings.size(); ++i)
			col_pairs.emplace_back(inner_output_bindings[i], o.inner_output_bindings[i]);
		for (size_t i = 0; i < children.size(); ++i)
		{
			if (!ExpressionsAlphaEqual(children[i].get(), o.children[i].get(), col_pairs))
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
		mix(static_cast<uint64_t>(subquery_kind));
		if (!subplan_semantic_key.empty())
		{
			for (unsigned char c : subplan_semantic_key)
				mix(static_cast<uint64_t>(c));
		}
		else
		{
			mix(reinterpret_cast<uintptr_t>(subquery_plan.get()));
		}
		mix(empty_array_const ? empty_array_const->Hash() : 0ULL);
		mix(static_cast<uint64_t>(children.size()));
		for (const auto &ch : children)
			mix(HashExpressionAlpha(ch.get(), inner_output_bindings));
		return h;
	}
};

}  // namespace yaap
