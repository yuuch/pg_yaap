#pragma once

#include "functions/bound_function.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

class LogicalOperator;

class UnsupportedQueryException : public std::runtime_error {
public:
	using std::runtime_error::runtime_error;
};

enum class ExpressionType {
	BOUND_COLUMN_REF,
	BOUND_CONSTANT,
	BOUND_AGGREGATE,
	BOUND_COMPARISON,
	BOUND_FUNCTION,
	BOUND_CONJUNCTION,
	BOUND_SUBQUERY,
	OPAQUE
};

struct TableIndex {
	size_t index = 0;
};

struct ProjectionIndex {
	size_t index = 0;
};

struct ColumnBinding {
	TableIndex table_index;
	ProjectionIndex column_index;
};

struct ColumnTypeInfo {
	core::LogicalType logical_type = core::LogicalType::Invalid();

	ColumnTypeInfo() = default;
	explicit ColumnTypeInfo(core::LogicalType t) : logical_type(t) {}
};

enum class ConjunctionKind : uint8_t {
	AND = 0,
	OR  = 1,
	NOT = 2,
};

inline const char *
ConjunctionKindName(ConjunctionKind kind) noexcept
{
	switch (kind)
	{
		case ConjunctionKind::AND: return "and";
		case ConjunctionKind::OR:  return "or";
		case ConjunctionKind::NOT: return "not";
	}
	return "unknown";
}

enum class AggregateKind : uint8_t {
	UNKNOWN = 0,
	COUNT_STAR,
	COUNT,
	SUM,
	AVG,
	MIN,
	MAX,
	STDDEV_SAMP,
	BOOL_AND,
	BOOL_OR,
	BIT_AND,
	BIT_OR,
	BIT_XOR,
};

inline const char *
AggregateKindName(AggregateKind kind) noexcept
{
	switch (kind)
	{
		case AggregateKind::COUNT_STAR:  return "count_star";
		case AggregateKind::COUNT:       return "count";
		case AggregateKind::SUM:         return "sum";
		case AggregateKind::AVG:         return "avg";
		case AggregateKind::MIN:         return "min";
		case AggregateKind::MAX:         return "max";
		case AggregateKind::STDDEV_SAMP: return "stddev_samp";
		case AggregateKind::BOOL_AND:    return "bool_and";
		case AggregateKind::BOOL_OR:     return "bool_or";
		case AggregateKind::BIT_AND:     return "bit_and";
		case AggregateKind::BIT_OR:      return "bit_or";
		case AggregateKind::BIT_XOR:     return "bit_xor";
		case AggregateKind::UNKNOWN:     return "unknown";
	}
	return "unknown";
}

class Expression {
public:
	ExpressionType type;
	core::LogicalType return_type = core::LogicalType::Invalid();

	virtual ~Expression() = default;

protected:
	explicit Expression(ExpressionType type,
						core::LogicalType ret_type = core::LogicalType::Invalid())
		: type(type), return_type(ret_type) {}
};

class BoundColumnRefExpression : public Expression {
public:
	ColumnBinding binding;
	std::string table_name;
	std::string column_name;
	bool not_null = false;

	BoundColumnRefExpression(ColumnBinding binding,
							 std::string table_name,
							 std::string column_name,
							 core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_COLUMN_REF, ret_type),
		  binding(binding),
		  table_name(std::move(table_name)),
		  column_name(std::move(column_name)) {}

	std::unique_ptr<BoundColumnRefExpression> Clone() const
	{
		auto copy = std::make_unique<BoundColumnRefExpression>(
			binding, table_name, column_name, return_type);
		copy->not_null = not_null;
		return copy;
	}
};

class BoundConstantExpression : public Expression {
public:
	std::string value;
	bool is_null = false;
	core::LogicalType logical_type = core::LogicalType::Invalid();
	bool has_int64_value = false;
	int64_t int64_value = 0;
	bool has_wide128_value = false;
	core::NumericWideInt wide128_value = 0;
	bool has_float8_value = false;
	double float8_value = 0.0;
	bool has_raw_bytes = false;
	std::string raw_bytes;

	BoundConstantExpression(std::string value,
							bool is_null,
							core::LogicalType logical_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_CONSTANT, logical_type),
		  value(std::move(value)),
		  is_null(is_null),
		  logical_type(logical_type) {}

	std::unique_ptr<BoundConstantExpression> Clone() const
	{
		auto copy = std::make_unique<BoundConstantExpression>(value, is_null, logical_type);
		copy->has_int64_value = has_int64_value;
		copy->int64_value = int64_value;
		copy->has_wide128_value = has_wide128_value;
		copy->wide128_value = wide128_value;
		copy->has_float8_value = has_float8_value;
		copy->float8_value = float8_value;
		copy->has_raw_bytes = has_raw_bytes;
		copy->raw_bytes = raw_bytes;
		return copy;
	}
};

class BoundFunctionExpression : public Expression {
public:
	std::string function_name;
	core::BoundFunction bound_fn{};
	uint32_t winref = 0;  /* Non-zero when originating from a window expression reference */
	std::vector<std::unique_ptr<Expression>> children;

	explicit BoundFunctionExpression(std::string function_name)
		: Expression(ExpressionType::BOUND_FUNCTION),
		  function_name(std::move(function_name)) {}

	BoundFunctionExpression(std::string function_name,
							core::BoundFunction bound_fn,
							core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_FUNCTION, ret_type),
		  function_name(std::move(function_name)),
		  bound_fn(std::move(bound_fn)) {}

	std::unique_ptr<BoundFunctionExpression> CloneHeader() const
	{
		auto copy = std::make_unique<BoundFunctionExpression>(function_name, bound_fn, return_type);
		copy->winref = winref;
		return copy;
	}
};

class BoundAggregateExpression : public Expression {
public:
	std::string function_name;
	AggregateKind agg_kind = AggregateKind::UNKNOWN;
	bool is_distinct = false;
	std::vector<std::unique_ptr<Expression>> children;

	BoundAggregateExpression(std::string function_name,
							 AggregateKind agg_kind,
							 bool is_distinct,
							 core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_AGGREGATE, ret_type),
		  function_name(std::move(function_name)),
		  agg_kind(agg_kind),
		  is_distinct(is_distinct) {}

	std::unique_ptr<BoundAggregateExpression> CloneHeader() const
	{
		return std::make_unique<BoundAggregateExpression>(
			function_name, agg_kind, is_distinct, return_type);
	}
};

class BoundConjunctionExpression : public Expression {
public:
	ConjunctionKind conjunction_kind;
	std::vector<std::unique_ptr<Expression>> children;

	explicit BoundConjunctionExpression(ConjunctionKind kind)
		: Expression(ExpressionType::BOUND_CONJUNCTION, core::LogicalType::Boolean()),
		  conjunction_kind(kind) {}
};

struct SynthesizedBinaryBinding {
	core::BoundFunction bound_fn{};
	core::LogicalType return_type = core::LogicalType::Invalid();
	core::NativeKernelId lhs_cast_kernel = core::NativeKernelId::kNone;
	core::LogicalType lhs_cast_type = core::LogicalType::Invalid();
	core::NativeKernelId rhs_cast_kernel = core::NativeKernelId::kNone;
	core::LogicalType rhs_cast_type = core::LogicalType::Invalid();
};

bool ExpressionIsUnwrappedConstant(const Expression *expr) noexcept;

core::LogicalType ComputeDecimalBinaryResultType(core::NativeKernelId kid,
												 core::LogicalType lhs_type,
												 core::LogicalType rhs_type,
												 bool has_const_operand) noexcept;

bool TryResolveComparisonBinding(const std::string &op_symbol,
								 core::LogicalType lhs_type,
								 core::LogicalType rhs_type,
								 SynthesizedBinaryBinding &out);

bool TryResolveBinaryArithBinding(const std::string &op_symbol,
								  core::LogicalType lhs_type,
								  core::LogicalType rhs_type,
								  bool has_const_operand,
								  SynthesizedBinaryBinding &out);

std::unique_ptr<BoundFunctionExpression> MakeBoundComparison(const std::string &op_symbol,
															 std::unique_ptr<Expression> lhs,
															 std::unique_ptr<Expression> rhs);

std::unique_ptr<BoundFunctionExpression> MakeBoundBinaryArith(const std::string &op_symbol,
															  std::unique_ptr<Expression> lhs,
															  std::unique_ptr<Expression> rhs);

std::string BoundFunctionFingerprint(const BoundFunctionExpression &fn);

}  // namespace yaap
