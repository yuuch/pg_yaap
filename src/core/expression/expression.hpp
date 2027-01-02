#pragma once

#include "functions/aggregate_function.hpp"
#include "functions/bound_function.hpp"
#include "types/decimal.hpp"
#include "types/logical_type.hpp"
#include "types/value.hpp"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

/*
 * Thrown when an internal planner or physical-plan invariant is violated
 * (e.g., an unresolved ColumnBinding after normalization). Unlike
 * UnsupportedQueryException, this indicates an internal planner bug rather
 * than an unsupported query shape and must not silently fall back.
 */
class InternalPlanInvariantException : public std::logic_error {
public:
	using std::logic_error::logic_error;
};

enum class ExpressionType {
	BOUND_COLUMN_REF,
	BOUND_CONSTANT,
	BOUND_SQL_VALUE,
	BOUND_PARAM,
	BOUND_AGGREGATE,
	BOUND_FUNCTION,
	BOUND_CONJUNCTION,
	BOUND_CASE,
	BOUND_CAST,
	BOUND_SUBQUERY,
	BOUND_LET
};

struct TableIndex {
	size_t index = 0;

	constexpr bool operator==(const TableIndex &other) const noexcept
	{
		return index == other.index;
	}
	constexpr bool operator!=(const TableIndex &other) const noexcept
	{
		return index != other.index;
	}
};

struct ProjectionIndex {
	size_t index = 0;

	constexpr bool operator==(const ProjectionIndex &other) const noexcept
	{
		return index == other.index;
	}
	constexpr bool operator!=(const ProjectionIndex &other) const noexcept
	{
		return index != other.index;
	}
};

struct ColumnBinding {
	static constexpr size_t kInvalidIndex = SIZE_MAX;

	TableIndex table_index;
	ProjectionIndex column_index;

	static constexpr ColumnBinding Invalid() noexcept
	{
		return ColumnBinding{TableIndex{kInvalidIndex}, ProjectionIndex{kInvalidIndex}};
	}

	constexpr bool IsValid() const noexcept
	{
		return table_index.index != kInvalidIndex && column_index.index != kInvalidIndex;
	}

	constexpr bool operator==(const ColumnBinding &other) const noexcept
	{
		return table_index == other.table_index && column_index == other.column_index;
	}

	constexpr bool operator!=(const ColumnBinding &other) const noexcept
	{
		return !(*this == other);
	}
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

class Expression {
public:
	ExpressionType type;
	core::LogicalType return_type = core::LogicalType::Invalid();

	virtual ~Expression() = default;

	virtual std::unique_ptr<Expression> Copy() const = 0;
	virtual bool Equals(const Expression &other) const = 0;
	virtual uint64_t Hash() const = 0;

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

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundConstantExpression : public Expression {
public:
	core::Value val;

	explicit BoundConstantExpression(core::Value value)
		: Expression(ExpressionType::BOUND_CONSTANT, value.type()),
		  val(std::move(value)) {}

	BoundConstantExpression(std::string text,
							bool is_null,
							core::LogicalType logical_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_CONSTANT, logical_type),
		  val(core::Value::FromText(logical_type, std::move(text), is_null)) {}

	bool IsNull() const noexcept { return val.IsNull(); }
	const std::string &Text() const noexcept { return val.Text(); }

	std::unique_ptr<BoundConstantExpression> Clone() const
	{
		return std::make_unique<BoundConstantExpression>(val);
	}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundSqlValueExpression : public Expression {
public:
	uint16_t op_tag = 0;
	uint32_t type_tag = 0;
	int32_t typmod = -1;
	std::string name;

	BoundSqlValueExpression(uint16_t op_tag,
							uint32_t type_tag,
							int32_t typmod,
							std::string name,
							core::LogicalType ret_type)
		: Expression(ExpressionType::BOUND_SQL_VALUE, ret_type),
		  op_tag(op_tag),
		  type_tag(type_tag),
		  typmod(typmod),
		  name(std::move(name)) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundParamExpression : public Expression {
public:
	uint32_t param_id = 0;
	uint32_t type_tag = 0;
	int32_t typmod = -1;
	uint32_t collation_tag = 0;
	std::string name;

	BoundParamExpression(uint32_t param_id,
						 uint32_t type_tag,
						 int32_t typmod,
						 uint32_t collation_tag,
						 std::string name,
						 core::LogicalType ret_type)
		: Expression(ExpressionType::BOUND_PARAM, ret_type),
		  param_id(param_id),
		  type_tag(type_tag),
		  typmod(typmod),
		  collation_tag(collation_tag),
		  name(std::move(name)) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundFunctionExpression : public Expression {
public:
	std::string function_name;
	core::BoundFunction bound_fn{};
	uint32_t winref = 0;  /* Non-zero when originating from a window expression reference */
	std::vector<std::unique_ptr<Expression>> children;
	std::unique_ptr<Expression> filter_expr; /* Optional FILTER (WHERE ...) on window calls */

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

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

struct AggregateOrderKey {
	std::unique_ptr<Expression> expr;
	bool ascending = true;
	bool nulls_first = false;
	uint32_t collation_tag = 0;
	bool byte_orderable = false;
};

class BoundAggregateExpression : public Expression {
public:
	std::string function_name;
	core::BoundAggregateFunction bound_agg{};
	bool is_distinct = false;
	bool is_ordered_set = false;
	bool distinct_keep_nulls = false;
	std::vector<std::unique_ptr<Expression>> children;
	std::unique_ptr<Expression> filter_expr;
	std::vector<AggregateOrderKey> order_by;
	std::vector<std::unique_ptr<Expression>> direct_args;

	BoundAggregateExpression(std::string function_name,
							 core::BoundAggregateFunction bound_agg,
							 bool is_distinct,
							 core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_AGGREGATE, ret_type),
		  function_name(std::move(function_name)),
		  bound_agg(std::move(bound_agg)),
		  is_distinct(is_distinct) {}

	std::unique_ptr<BoundAggregateExpression> CloneHeader() const
	{
		auto copy = std::make_unique<BoundAggregateExpression>(
			function_name, bound_agg, is_distinct, return_type);
		copy->is_ordered_set = is_ordered_set;
		copy->distinct_keep_nulls = distinct_keep_nulls;
		return copy;
	}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundConjunctionExpression : public Expression {
public:
	ConjunctionKind conjunction_kind;
	std::vector<std::unique_ptr<Expression>> children;

	explicit BoundConjunctionExpression(ConjunctionKind kind)
		: Expression(ExpressionType::BOUND_CONJUNCTION, core::LogicalType::Boolean()),
		  conjunction_kind(kind) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

struct CaseCheck {
	std::unique_ptr<Expression> when_expr;
	std::unique_ptr<Expression> then_expr;
};

class BoundCaseExpression : public Expression {
public:
	std::vector<CaseCheck> case_checks;
	std::unique_ptr<Expression> else_expr;

	explicit BoundCaseExpression(core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_CASE, ret_type) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundCastExpression : public Expression {
public:
	std::unique_ptr<Expression> child;
	bool try_cast = false;
	core::BoundFunction bound_fn{};

	BoundCastExpression(std::unique_ptr<Expression> child,
						core::LogicalType target_type,
						core::BoundFunction bound_fn = core::BoundFunction{},
						bool try_cast = false)
		: Expression(ExpressionType::BOUND_CAST, target_type),
		  child(std::move(child)),
		  try_cast(try_cast),
		  bound_fn(std::move(bound_fn)) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

class BoundLetExpression : public Expression {
public:
	TableIndex let_table_index;
	std::vector<std::unique_ptr<Expression>> bindings;
	std::unique_ptr<Expression> body;

	BoundLetExpression(TableIndex let_table_index,
					   std::vector<std::unique_ptr<Expression>> bindings,
					   std::unique_ptr<Expression> body,
					   core::LogicalType ret_type = core::LogicalType::Invalid())
		: Expression(ExpressionType::BOUND_LET,
					 ret_type.IsValid()
						 ? ret_type
						 : (body != nullptr ? body->return_type : core::LogicalType::Invalid())),
		  let_table_index(let_table_index),
		  bindings(std::move(bindings)),
		  body(std::move(body)) {}

	std::unique_ptr<Expression> Copy() const override;
	bool Equals(const Expression &other) const override;
	uint64_t Hash() const override;
};

bool ExpressionsAlphaEqual(
	const Expression *lhs,
	const Expression *rhs,
	const std::vector<std::pair<ColumnBinding, ColumnBinding>> &bound_col_pairs);

uint64_t HashExpressionAlpha(
	const Expression *expr,
	const std::vector<ColumnBinding> &bound_cols);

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

namespace core {

/*
 * Host-neutral cast-classification and unwrapping helpers based on typed
 * BoundCastExpression nodes and NativeKernelId cast kernels.
 */
inline bool
IsBoundCastLikeFunction(const yaap::BoundFunctionExpression *func) noexcept
{
	if (func == nullptr || func->winref != 0 || func->filter_expr != nullptr ||
		func->children.size() != 1 || func->children[0] == nullptr)
		return false;
	if (func->bound_fn.IsValid())
	{
		return func->bound_fn.provider == FunctionProviderKind::NATIVE &&
			   func->bound_fn.signature.arg_types.size() == 1 &&
			   IsNativeCastKernel(func->bound_fn.native_kernel_id);
	}
	return func->function_name == "cast";
}

/* Determine whether casting `child_expr` to `expr->return_type` preserves value semantics transparently. */
inline bool
IsTransparentCastSpec(const yaap::Expression *expr,
					  const yaap::Expression *child_expr,
					  NativeKernelId kid,
					  KernelBindData bind_data = KernelBindData::None()) noexcept
{
	if (expr == nullptr || child_expr == nullptr)
		return false;
	const auto &src = child_expr->return_type;
	const auto &dst = expr->return_type;
	if (!src.IsValid() || !dst.IsValid())
		return false;
	/* Single-byte CHAR1 ("char") casts change signedness or octal-escape
	 * representation and are never transparent across different LogicalTypeIds. */
	if ((src.id == LogicalTypeId::CHAR1 ||
		 dst.id == LogicalTypeId::CHAR1) &&
		src.id != dst.id)
		return false;
	switch (kid)
	{
		case NativeKernelId::kCopySlot:
		case NativeKernelId::kCastReinterpret:
		case NativeKernelId::kChar1ByteToStr:
			return src.SameLogicalKind(dst) &&
				   src.collation_tag == dst.collation_tag &&
				   src.capabilities == dst.capabilities &&
				   src.TrimsTrailingSpaces() == dst.TrimsTrailingSpaces();
		case NativeKernelId::kCastIntToDec:
		{
			if (!src.IsIntegral() || src.id == LogicalTypeId::BOOLEAN ||
				dst.id != LogicalTypeId::DECIMAL || dst.scale < 0)
				return false;
			const int src_digits = (src.id == LogicalTypeId::TINYINT) ? 3
								 : (src.id == LogicalTypeId::SMALLINT) ? 5
								 : (src.id == LogicalTypeId::INTEGER || src.id == LogicalTypeId::UINTEGER) ? 10
								 : (src.id == LogicalTypeId::BIGINT) ? 19
								 : 39;
			if (!dst.IsUnconstrainedDecimal() && dst.precision > 0 &&
				(static_cast<int>(dst.precision) - static_cast<int>(dst.scale)) < src_digits)
				return false;
			if (bind_data.kind == BindDataKind::NUMERIC_TYPMOD)
			{
				const int tp = static_cast<int>(bind_data.AsNumericTypmodPrecision());
				const int ts = static_cast<int>(bind_data.scale);
				if ((tp - ts) < src_digits)
					return false;
			}
			return true;
		}
		case NativeKernelId::kCastDecToDec:
			if (src.id != LogicalTypeId::DECIMAL || dst.id != LogicalTypeId::DECIMAL)
				return false;
			if (dst.scale < src.scale)
				return false;
			if (PhysicalTypeByteWidth(dst.StoragePhysicalType()) <
				PhysicalTypeByteWidth(src.StoragePhysicalType()))
				return false;
			if (!dst.IsUnconstrainedDecimal() && dst.precision > 0)
			{
				if (src.IsUnconstrainedDecimal() || src.precision == 0 ||
					(static_cast<int>(dst.precision) - static_cast<int>(dst.scale)) <
						(static_cast<int>(src.precision) - static_cast<int>(src.scale)))
					return false;
			}
			if (bind_data.kind == BindDataKind::NUMERIC_TYPMOD)
			{
				const int tp = static_cast<int>(bind_data.AsNumericTypmodPrecision());
				const int ts = static_cast<int>(bind_data.scale);
				if (src.IsUnconstrainedDecimal() || src.precision == 0 ||
					ts < static_cast<int>(src.scale) ||
					(tp - ts) < (static_cast<int>(src.precision) - static_cast<int>(src.scale)))
					return false;
			}
			return true;
		case NativeKernelId::kCastFloatToFloat:
			return src.id == dst.id ||
				   PhysicalTypeByteWidth(dst.physical_type) >= PhysicalTypeByteWidth(src.physical_type);
		case NativeKernelId::kCastIntToInt:
		{
			if (src.id == LogicalTypeId::BOOLEAN ||
				dst.id == LogicalTypeId::BOOLEAN)
				return false;
			const uint16_t sw = PhysicalTypeByteWidth(src.physical_type);
			const uint16_t dw = PhysicalTypeByteWidth(dst.physical_type);
			return src.id == dst.id ||
				   (src.IsSignedIntegral() && dst.IsSignedIntegral() && dw >= sw) ||
				   (src.id == LogicalTypeId::UINTEGER && dst.IsSignedIntegral() && dw > 4);
		}
		default:
			return false;
	}
}

/* Return true if `func` is a single-argument transparent cast function node. */
inline bool
IsTransparentCastExprNode(const yaap::BoundFunctionExpression *func) noexcept
{
	if (!IsBoundCastLikeFunction(func))
		return false;
	if (func->bound_fn.IsValid())
	{
		return IsTransparentCastSpec(
			func, func->children[0].get(), func->bound_fn.native_kernel_id, func->bound_fn.bind_data);
	}
	const auto &src = func->children[0]->return_type;
	const auto &dst = func->return_type;
	if (!src.IsValid() || !dst.IsValid())
		return false;
	if ((src.id == LogicalTypeId::CHAR1 || dst.id == LogicalTypeId::CHAR1) && src.id != dst.id)
		return false;
	if (src.id == dst.id)
		return dst.id != LogicalTypeId::BPCHAR || dst.fixed_byte_len == 0 || dst.fixed_byte_len >= src.fixed_byte_len;
	if ((src.id == LogicalTypeId::VARCHAR || src.id == LogicalTypeId::BPCHAR) &&
		(dst.id == LogicalTypeId::VARCHAR || (dst.id == LogicalTypeId::BPCHAR && dst.fixed_byte_len == 0)))
		return true;
	if (src.IsSignedIntegral() && dst.IsSignedIntegral())
		return PhysicalTypeByteWidth(dst.physical_type) >= PhysicalTypeByteWidth(src.physical_type);
	return false;
}

/* Return true if `cast` is a transparent BOUND_CAST expression node. */
inline bool
IsTransparentCastExprNode(const yaap::BoundCastExpression *cast) noexcept
{
	if (cast == nullptr || cast->child == nullptr)
		return false;
	if (!cast->bound_fn.IsValid())
	{
		const auto &src = cast->child->return_type;
		const auto &dst = cast->return_type;
		return src.IsValid() && dst.IsValid() && src.id == dst.id;
	}
	if (cast->bound_fn.provider != FunctionProviderKind::NATIVE)
		return false;
	return IsTransparentCastSpec(
		cast, cast->child.get(), cast->bound_fn.native_kernel_id, cast->bound_fn.bind_data);
}

/* Strip leading transparent casts around an expression and return the inner expression. */
inline const yaap::Expression *
UnwrapTransparentCastExpr(const yaap::Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			if (!IsTransparentCastExprNode(cast))
				return expr;
			expr = cast->child.get();
			continue;
		}
		if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			const auto *func = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (!IsTransparentCastExprNode(func))
				return expr;
			expr = func->children[0].get();
			continue;
		}
		return expr;
	}
	return nullptr;
}

/* Return the underlying BoundColumnRefExpression if `expr` unwraps to a column ref, else nullptr. */
inline const yaap::BoundColumnRefExpression *
UnwrapTransparentCastColumn(const yaap::Expression *expr) noexcept
{
	const auto *unwrapped = UnwrapTransparentCastExpr(expr);
	if (unwrapped != nullptr && unwrapped->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		return static_cast<const yaap::BoundColumnRefExpression *>(unwrapped);
	return nullptr;
}

/* Strip leading casts used by statistics / join-order equality extraction. */
inline yaap::Expression *
UnwrapStatsCastExpression(yaap::Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == yaap::ExpressionType::BOUND_CAST)
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expr);
			if (cast->child == nullptr)
				break;
			expr = cast->child.get();
			continue;
		}
		if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			auto *func = static_cast<yaap::BoundFunctionExpression *>(expr);
			if (IsBoundCastLikeFunction(func))
			{
				expr = func->children[0].get();
				continue;
			}
		}
		break;
	}
	return expr;
}

/* Strip leading numeric/float coercions around a LIMIT / OFFSET expression. */
inline const yaap::Expression *
UnwrapLimitCoercionExpr(const yaap::Expression *expr) noexcept
{
	while (expr != nullptr)
	{
		if (expr->type == yaap::ExpressionType::BOUND_CAST)
		{
			const auto &cast = static_cast<const yaap::BoundCastExpression &>(*expr);
			if (cast.child != nullptr &&
				(cast.return_type.IsNumericOrInt() || cast.return_type.IsFloatingPoint()))
			{
				expr = cast.child.get();
				continue;
			}
			return nullptr;
		}
		if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			const auto &func = static_cast<const yaap::BoundFunctionExpression &>(*expr);
			if (IsBoundCastLikeFunction(&func) &&
				(func.return_type.IsNumericOrInt() || func.return_type.IsFloatingPoint()))
			{
				expr = func.children[0].get();
				continue;
			}
			return nullptr;
		}
		return expr;
	}
	return nullptr;
}

inline bool
TryParseLimitUInt64Text(const std::string &text, uint64_t &out) noexcept
{
	const char *ptr = text.c_str();
	while (*ptr != '\0' && std::isspace(static_cast<unsigned char>(*ptr)))
		++ptr;
	if (*ptr == '\0' || *ptr == '-')
		return false;
	char *end = nullptr;
	errno = 0;
	const unsigned long long value = std::strtoull(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<uint64_t>(value);
	return true;
}

inline bool
TryParseLimitConstantUInt64(const yaap::Expression *expr, uint64_t &out) noexcept
{
	const auto *inner = UnwrapLimitCoercionExpr(expr);
	if (inner == nullptr || inner->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto &c = static_cast<const yaap::BoundConstantExpression &>(*inner);
	if (c.IsNull())
		return false;
	if (c.return_type.id == LogicalTypeId::DECIMAL)
	{
		NumericWideInt raw = 0;
		if (c.val.HasInt128())
			raw = c.val.GetInt128();
		else if (c.val.HasInt64())
			raw = DecimalWiden(c.val.GetInt64());
		else
			return TryParseLimitUInt64Text(c.Text(), out);

		if (DecimalClassify(raw) != DecimalSpecial::kNone)
			return false;
		const int scale = static_cast<int>(c.return_type.scale);
		if (scale < 0 || scale > 38)
			return false;
		NumericWideInt divisor = WideIntFromInt64(1);
		for (int i = 0; i < scale; ++i)
			divisor *= WideIntFromInt64(10);
		/* Match PostgreSQL numeric_int8: round half away from zero. */
		const bool is_neg = (raw < WideIntFromInt64(0));
		const NumericWideInt mag = is_neg ? -raw : raw;
		NumericWideInt quot = mag / divisor;
		const NumericWideInt rem = mag - quot * divisor;
		if (scale > 0 && rem * WideIntFromInt64(2) >= divisor)
			quot += WideIntFromInt64(1);
		if (is_neg)
		{
			if (quot != WideIntFromInt64(0))
				return false;
			out = 0;
			return true;
		}
		if (quot > WideIntFromInt64(std::numeric_limits<int64_t>::max()))
			return false;
		out = static_cast<uint64_t>(WideIntLow64(quot));
		return true;
	}
	if (c.return_type.IsFloatingPoint())
	{
		double dv = 0.0;
		if (c.val.HasFloat64())
			dv = c.val.GetFloat64();
		else
		{
			char *end = nullptr;
			errno = 0;
			dv = std::strtod(c.Text().c_str(), &end);
			if (errno != 0 || end == c.Text().c_str() || (end != nullptr && *end != '\0'))
				return false;
		}
		if (!std::isfinite(dv))
			return false;
		/* Match PostgreSQL dtoi8 / ftoi8: rint() round-half-to-even. */
		const double rounded = std::nearbyint(dv);
		if (rounded < 0.0 || rounded >= 9223372036854775808.0)
			return false;
		out = static_cast<uint64_t>(static_cast<int64_t>(rounded));
		return true;
	}
	if (c.val.HasInt64())
	{
		const int64_t val = c.val.GetInt64();
		if (val < 0)
			return false;
		out = static_cast<uint64_t>(val);
		return true;
	}
	return TryParseLimitUInt64Text(c.Text(), out);
}

inline bool
IsNullLimitConstantExpr(const yaap::Expression *expr) noexcept
{
	if (expr == nullptr)
		return true;
	const auto *inner = UnwrapLimitCoercionExpr(expr);
	return inner != nullptr &&
		   inner->type == yaap::ExpressionType::BOUND_CONSTANT &&
		   static_cast<const yaap::BoundConstantExpression &>(*inner).IsNull();
}

inline bool
IsLimitRuntimeParamExpr(const yaap::Expression *expr) noexcept
{
	const auto *inner = UnwrapLimitCoercionExpr(expr);
	return inner != nullptr &&
		   inner->type == yaap::ExpressionType::BOUND_PARAM &&
		   inner->return_type.IsIntegral();
}

bool IsBoundAggregateKernelNonThrowing(
	const yaap::BoundAggregateExpression &agg,
	bool allow_single_table_i16_sum_i64 = false) noexcept;

bool IsGuaranteedNonThrowingExpr(const yaap::Expression *expr,
								 bool allow_window_ref = false,
								 bool allow_single_table_i16_sum_i64 = false) noexcept;

bool IsFusionSafeAggregateExpr(const yaap::BoundAggregateExpression *agg) noexcept;

}  // namespace core

}  // namespace yaap
