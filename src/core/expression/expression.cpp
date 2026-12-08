#include "expression/expression.hpp"
#include "functions/function_registry.hpp"

#include <algorithm>
#include <functional>
#include <sstream>

namespace yaap {

namespace {

inline core::LogicalType
PromoteIntTypes(core::LogicalType a, core::LogicalType b) noexcept
{
	if (a.id == core::LogicalTypeId::INVALID || a.id == core::LogicalTypeId::UNTYPED_NULL) return b;
	if (b.id == core::LogicalTypeId::INVALID || b.id == core::LogicalTypeId::UNTYPED_NULL) return a;
	if (a.id == b.id) return a;
	if ((a.id == core::LogicalTypeId::BIGINT || b.id == core::LogicalTypeId::BIGINT) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Bigint();
	if ((a.id == core::LogicalTypeId::INTEGER || b.id == core::LogicalTypeId::INTEGER) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Integer();
	if ((a.id == core::LogicalTypeId::SMALLINT || b.id == core::LogicalTypeId::SMALLINT) &&
		a.IsSignedIntegral() && b.IsSignedIntegral())
		return core::LogicalType::Smallint();
	if (a.id == core::LogicalTypeId::DECIMAL || b.id == core::LogicalTypeId::DECIMAL)
		return a.id == core::LogicalTypeId::DECIMAL ? a : b;
	if (a.id == core::LogicalTypeId::DOUBLE || b.id == core::LogicalTypeId::DOUBLE)
		return core::LogicalType::Double();
	if (a.id == core::LogicalTypeId::REAL || b.id == core::LogicalTypeId::REAL)
		return core::LogicalType::Real();
	return a;
}

inline bool
TrySelectImplicitCastKernel(core::LogicalType src_type,
							core::LogicalType target_type,
							core::NativeKernelId &out_kid) noexcept
{
	if (!target_type.IsValid() || !src_type.IsValid() || src_type.id == target_type.id)
		return false;

	core::NativeKernelId kid = core::NativeKernelId::kNone;
	if (src_type.IsIntegral() && target_type.IsIntegral())
		kid = core::NativeKernelId::kCastIntToInt;
	else if (src_type.IsIntegral() && target_type.id == core::LogicalTypeId::DECIMAL)
		kid = core::NativeKernelId::kCastIntToDec;
	else if (src_type.IsIntegral() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastIntToFloat;
	else if (src_type.id == core::LogicalTypeId::DECIMAL && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastDecToFloat;
	else if (src_type.IsFloatingPoint() && target_type.IsFloatingPoint())
		kid = core::NativeKernelId::kCastFloatToFloat;

	if (kid == core::NativeKernelId::kNone)
		return false;
	out_kid = kid;
	return true;
}

inline std::unique_ptr<Expression>
WrapWithCastKernel(std::unique_ptr<Expression> expr,
				   core::NativeKernelId kid,
				   core::LogicalType target_type)
{
	if (!expr || kid == core::NativeKernelId::kNone || !target_type.IsValid())
		return expr;
	const auto &reg = core::FunctionRegistry::Instance();
	auto bf = reg.MakeNativeBoundFunction(kid, "cast", {expr->return_type}, target_type);
	return std::make_unique<BoundCastExpression>(std::move(expr), target_type, std::move(bf), false);
}

inline bool
SymbolToCmpKind(const std::string &sym, core::CmpKind &out) noexcept
{
	if (sym == "=" || sym == "==") { out = core::CmpKind::EQ; return true; }
	if (sym == "<>" || sym == "!=") { out = core::CmpKind::NE; return true; }
	if (sym == "<") { out = core::CmpKind::LT; return true; }
	if (sym == "<=") { out = core::CmpKind::LE; return true; }
	if (sym == ">") { out = core::CmpKind::GT; return true; }
	if (sym == ">=") { out = core::CmpKind::GE; return true; }
	if (sym == "is_distinct") { out = core::CmpKind::IS_DISTINCT; return true; }
	if (sym == "is_not_distinct") { out = core::CmpKind::IS_NOT_DISTINCT; return true; }
	return false;
}

inline void
HashMix(uint64_t &h, uint64_t v) noexcept
{
	h ^= v;
	h *= 1099511628211ULL;
}

inline void
HashString(uint64_t &h, const std::string &s) noexcept
{
	HashMix(h, static_cast<uint64_t>(s.size()));
	for (unsigned char c : s)
		HashMix(h, static_cast<uint64_t>(c));
}

inline void
HashLogicalType(uint64_t &h, const core::LogicalType &t) noexcept
{
	HashMix(h, static_cast<uint64_t>(t.id));
	HashMix(h, static_cast<uint64_t>(t.physical_type));
	HashMix(h, static_cast<uint64_t>(t.capabilities));
	HashMix(h, static_cast<uint64_t>(t.precision));
	HashMix(h, static_cast<uint64_t>(static_cast<uint8_t>(t.scale)));
	HashMix(h, static_cast<uint64_t>(t.flags));
	HashMix(h, static_cast<uint64_t>(t.fixed_byte_len));
	HashMix(h, static_cast<uint64_t>(t.ext_handle));
	HashMix(h, static_cast<uint64_t>(t.collation_tag));
}

inline uint64_t
HashBoundFunction(const core::BoundFunction &bf) noexcept
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(bf.provider));
	HashMix(h, static_cast<uint64_t>(bf.native_kernel_id));
	HashMix(h, bf.kernel_hash);
	HashMix(h, bf.bind_data.Hash());
	HashLogicalType(h, bf.signature.return_type);
	HashMix(h, static_cast<uint64_t>(bf.signature.arg_types.size()));
	for (const auto &at : bf.signature.arg_types)
		HashLogicalType(h, at);
	HashMix(h, static_cast<uint64_t>(bf.host_payload.size()));
	for (uint8_t b : bf.host_payload)
		HashMix(h, static_cast<uint64_t>(b));
	return h;
}

inline bool
BoundFunctionsEqual(const core::BoundFunction &a, const core::BoundFunction &b) noexcept
{
	if (a.provider != b.provider ||
		a.native_kernel_id != b.native_kernel_id ||
		a.kernel_hash != b.kernel_hash ||
		a.bind_data != b.bind_data ||
		!a.signature.return_type.ExactEquals(b.signature.return_type) ||
		a.signature.arg_types.size() != b.signature.arg_types.size() ||
		a.host_payload != b.host_payload)
		return false;
	for (size_t i = 0; i < a.signature.arg_types.size(); ++i)
	{
		if (!a.signature.arg_types[i].ExactEquals(b.signature.arg_types[i]))
			return false;
	}
	return true;
}

}  // namespace

std::unique_ptr<Expression>
BoundColumnRefExpression::Copy() const
{
	return Clone();
}

bool
BoundColumnRefExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_COLUMN_REF)
		return false;
	const auto &o = static_cast<const BoundColumnRefExpression &>(other);
	return binding.table_index.index == o.binding.table_index.index &&
		   binding.column_index.index == o.binding.column_index.index &&
		   return_type.ExactEquals(o.return_type);
}

uint64_t
BoundColumnRefExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_COLUMN_REF));
	HashMix(h, static_cast<uint64_t>(binding.table_index.index));
	HashMix(h, static_cast<uint64_t>(binding.column_index.index));
	HashLogicalType(h, return_type);
	return h;
}

std::unique_ptr<Expression>
BoundConstantExpression::Copy() const
{
	return Clone();
}

bool
BoundConstantExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto &o = static_cast<const BoundConstantExpression &>(other);
	return return_type.ExactEquals(o.return_type) &&
		   val.type().ExactEquals(o.val.type()) &&
		   val.Equals(o.val);
}

uint64_t
BoundConstantExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CONSTANT));
	HashLogicalType(h, return_type);
	HashLogicalType(h, val.type());
	HashMix(h, val.Hash());
	return h;
}

std::unique_ptr<Expression>
BoundSqlValueExpression::Copy() const
{
	return std::make_unique<BoundSqlValueExpression>(op_tag, type_tag, typmod, name, return_type);
}

bool
BoundSqlValueExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_SQL_VALUE)
		return false;
	const auto &o = static_cast<const BoundSqlValueExpression &>(other);
	return op_tag == o.op_tag &&
		   type_tag == o.type_tag &&
		   typmod == o.typmod &&
		   name == o.name &&
		   return_type.ExactEquals(o.return_type);
}

uint64_t
BoundSqlValueExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_SQL_VALUE));
	HashMix(h, static_cast<uint64_t>(op_tag));
	HashMix(h, static_cast<uint64_t>(type_tag));
	HashMix(h, static_cast<uint64_t>(static_cast<uint32_t>(typmod)));
	HashString(h, name);
	HashLogicalType(h, return_type);
	return h;
}

std::unique_ptr<Expression>
BoundParamExpression::Copy() const
{
	return std::make_unique<BoundParamExpression>(
		param_id, type_tag, typmod, collation_tag, name, return_type);
}

bool
BoundParamExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_PARAM)
		return false;
	const auto &o = static_cast<const BoundParamExpression &>(other);
	return param_id == o.param_id &&
		   type_tag == o.type_tag &&
		   typmod == o.typmod &&
		   collation_tag == o.collation_tag &&
		   return_type.ExactEquals(o.return_type);
}

uint64_t
BoundParamExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_PARAM));
	HashMix(h, static_cast<uint64_t>(param_id));
	HashMix(h, static_cast<uint64_t>(type_tag));
	HashMix(h, static_cast<uint64_t>(static_cast<uint32_t>(typmod)));
	HashMix(h, static_cast<uint64_t>(collation_tag));
	HashLogicalType(h, return_type);
	return h;
}

std::unique_ptr<Expression>
BoundFunctionExpression::Copy() const
{
	auto copy = CloneHeader();
	copy->children.reserve(children.size());
	for (const auto &ch : children)
		copy->children.push_back(ch ? ch->Copy() : nullptr);
	if (filter_expr)
		copy->filter_expr = filter_expr->Copy();
	return copy;
}

bool
BoundFunctionExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto &o = static_cast<const BoundFunctionExpression &>(other);
	if (function_name != o.function_name ||
		winref != o.winref ||
		!return_type.ExactEquals(o.return_type) ||
		!BoundFunctionsEqual(bound_fn, o.bound_fn) ||
		children.size() != o.children.size())
		return false;
	if ((filter_expr == nullptr) != (o.filter_expr == nullptr))
		return false;
	if (filter_expr && !filter_expr->Equals(*o.filter_expr))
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

uint64_t
BoundFunctionExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_FUNCTION));
	HashString(h, function_name);
	HashMix(h, static_cast<uint64_t>(winref));
	HashLogicalType(h, return_type);
	HashMix(h, HashBoundFunction(bound_fn));
	HashMix(h, static_cast<uint64_t>(children.size()));
	for (const auto &ch : children)
		HashMix(h, ch ? ch->Hash() : 0ULL);
	HashMix(h, filter_expr ? filter_expr->Hash() : 0ULL);
	return h;
}

std::unique_ptr<Expression>
BoundAggregateExpression::Copy() const
{
	auto copy = CloneHeader();
	copy->children.reserve(children.size());
	for (const auto &ch : children)
		copy->children.push_back(ch ? ch->Copy() : nullptr);
	if (filter_expr)
		copy->filter_expr = filter_expr->Copy();
	copy->order_by.reserve(order_by.size());
	for (const auto &ok : order_by)
		copy->order_by.push_back(AggregateOrderKey{
			ok.expr ? ok.expr->Copy() : nullptr,
			ok.ascending,
			ok.nulls_first,
			ok.collation_tag});
	copy->direct_args.reserve(direct_args.size());
	for (const auto &da : direct_args)
		copy->direct_args.push_back(da ? da->Copy() : nullptr);
	return copy;
}

bool
BoundAggregateExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_AGGREGATE)
		return false;
	const auto &o = static_cast<const BoundAggregateExpression &>(other);
	if (function_name != o.function_name ||
		!bound_agg.Equals(o.bound_agg) ||
		is_distinct != o.is_distinct ||
		is_ordered_set != o.is_ordered_set ||
		distinct_keep_nulls != o.distinct_keep_nulls ||
		!return_type.ExactEquals(o.return_type) ||
		children.size() != o.children.size() ||
		order_by.size() != o.order_by.size() ||
		direct_args.size() != o.direct_args.size())
		return false;
	if ((filter_expr == nullptr) != (o.filter_expr == nullptr))
		return false;
	if (filter_expr && !filter_expr->Equals(*o.filter_expr))
		return false;
	for (size_t i = 0; i < children.size(); ++i)
	{
		if ((children[i] == nullptr) != (o.children[i] == nullptr))
			return false;
		if (children[i] && !children[i]->Equals(*o.children[i]))
			return false;
	}
	for (size_t i = 0; i < order_by.size(); ++i)
	{
		if (order_by[i].ascending != o.order_by[i].ascending ||
			order_by[i].nulls_first != o.order_by[i].nulls_first ||
			order_by[i].collation_tag != o.order_by[i].collation_tag ||
			(order_by[i].expr == nullptr) != (o.order_by[i].expr == nullptr))
			return false;
		if (order_by[i].expr && !order_by[i].expr->Equals(*o.order_by[i].expr))
			return false;
	}
	for (size_t i = 0; i < direct_args.size(); ++i)
	{
		if ((direct_args[i] == nullptr) != (o.direct_args[i] == nullptr))
			return false;
		if (direct_args[i] && !direct_args[i]->Equals(*o.direct_args[i]))
			return false;
	}
	return true;
}

uint64_t
BoundAggregateExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_AGGREGATE));
	HashString(h, function_name);
	HashMix(h, bound_agg.Hash());
	HashMix(h, static_cast<uint64_t>(is_distinct ? 1 : 0));
	HashMix(h, static_cast<uint64_t>(is_ordered_set ? 1 : 0));
	HashMix(h, static_cast<uint64_t>(distinct_keep_nulls ? 1 : 0));
	HashLogicalType(h, return_type);
	HashMix(h, static_cast<uint64_t>(children.size()));
	for (const auto &ch : children)
		HashMix(h, ch ? ch->Hash() : 0ULL);
	HashMix(h, filter_expr ? filter_expr->Hash() : 0ULL);
	HashMix(h, static_cast<uint64_t>(order_by.size()));
	for (const auto &ok : order_by)
	{
		HashMix(h, ok.expr ? ok.expr->Hash() : 0ULL);
		HashMix(h, static_cast<uint64_t>((ok.ascending ? 1 : 0) | (ok.nulls_first ? 2 : 0)));
		HashMix(h, static_cast<uint64_t>(ok.collation_tag));
	}
	HashMix(h, static_cast<uint64_t>(direct_args.size()));
	for (const auto &da : direct_args)
		HashMix(h, da ? da->Hash() : 0ULL);
	return h;
}

std::unique_ptr<Expression>
BoundConjunctionExpression::Copy() const
{
	auto copy = std::make_unique<BoundConjunctionExpression>(conjunction_kind);
	copy->return_type = return_type;
	copy->children.reserve(children.size());
	for (const auto &ch : children)
		copy->children.push_back(ch ? ch->Copy() : nullptr);
	return copy;
}

bool
BoundConjunctionExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_CONJUNCTION)
		return false;
	const auto &o = static_cast<const BoundConjunctionExpression &>(other);
	if (conjunction_kind != o.conjunction_kind ||
		!return_type.ExactEquals(o.return_type) ||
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

uint64_t
BoundConjunctionExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CONJUNCTION));
	HashMix(h, static_cast<uint64_t>(conjunction_kind));
	HashLogicalType(h, return_type);
	HashMix(h, static_cast<uint64_t>(children.size()));
	for (const auto &ch : children)
		HashMix(h, ch ? ch->Hash() : 0ULL);
	return h;
}

std::unique_ptr<Expression>
BoundCaseExpression::Copy() const
{
	auto copy = std::make_unique<BoundCaseExpression>(return_type);
	copy->case_checks.reserve(case_checks.size());
	for (const auto &chk : case_checks)
	{
		CaseCheck cc;
		cc.when_expr = chk.when_expr ? chk.when_expr->Copy() : nullptr;
		cc.then_expr = chk.then_expr ? chk.then_expr->Copy() : nullptr;
		copy->case_checks.push_back(std::move(cc));
	}
	copy->else_expr = else_expr ? else_expr->Copy() : nullptr;
	return copy;
}

bool
BoundCaseExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_CASE)
		return false;
	const auto &o = static_cast<const BoundCaseExpression &>(other);
	if (!return_type.ExactEquals(o.return_type) || case_checks.size() != o.case_checks.size())
		return false;
	for (size_t i = 0; i < case_checks.size(); ++i)
	{
		const auto &a = case_checks[i];
		const auto &b = o.case_checks[i];
		if ((a.when_expr == nullptr) != (b.when_expr == nullptr) ||
			(a.then_expr == nullptr) != (b.then_expr == nullptr))
			return false;
		if (a.when_expr && !a.when_expr->Equals(*b.when_expr))
			return false;
		if (a.then_expr && !a.then_expr->Equals(*b.then_expr))
			return false;
	}
	if ((else_expr == nullptr) != (o.else_expr == nullptr))
		return false;
	if (else_expr && !else_expr->Equals(*o.else_expr))
		return false;
	return true;
}

uint64_t
BoundCaseExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CASE));
	HashLogicalType(h, return_type);
	HashMix(h, static_cast<uint64_t>(case_checks.size()));
	for (const auto &chk : case_checks)
	{
		HashMix(h, chk.when_expr ? chk.when_expr->Hash() : 0ULL);
		HashMix(h, chk.then_expr ? chk.then_expr->Hash() : 0ULL);
	}
	HashMix(h, else_expr ? else_expr->Hash() : 0ULL);
	return h;
}

std::unique_ptr<Expression>
BoundCastExpression::Copy() const
{
	return std::make_unique<BoundCastExpression>(
		child ? child->Copy() : nullptr,
		return_type,
		bound_fn,
		try_cast);
}

bool
BoundCastExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_CAST)
		return false;
	const auto &o = static_cast<const BoundCastExpression &>(other);
	if (!return_type.ExactEquals(o.return_type) ||
		try_cast != o.try_cast ||
		!BoundFunctionsEqual(bound_fn, o.bound_fn))
		return false;
	if ((child == nullptr) != (o.child == nullptr))
		return false;
	return child == nullptr || child->Equals(*o.child);
}

uint64_t
BoundCastExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CAST));
	HashLogicalType(h, return_type);
	HashMix(h, static_cast<uint64_t>(try_cast ? 1 : 0));
	HashMix(h, HashBoundFunction(bound_fn));
	HashMix(h, child ? child->Hash() : 0ULL);
	return h;
}

bool
ExpressionIsUnwrappedConstant(const Expression *expr) noexcept
{
	while (expr != nullptr && expr->type == ExpressionType::BOUND_CAST)
		expr = static_cast<const BoundCastExpression *>(expr)->child.get();
	return expr != nullptr && expr->type == ExpressionType::BOUND_CONSTANT;
}

core::LogicalType
ComputeDecimalBinaryResultType(core::NativeKernelId kid,
							   core::LogicalType lhs_type,
							   core::LogicalType rhs_type,
							   bool has_const_operand) noexcept
{
	const int8_t ls = lhs_type.scale;
	const int8_t rs = rhs_type.scale;
	const uint8_t lp = lhs_type.precision;
	const uint8_t rp = rhs_type.precision;
	int8_t out_scale = std::max(ls, rs);
	if (kid == core::NativeKernelId::kMulDec)
	{
		out_scale = static_cast<int8_t>(
			std::min<int>(18, static_cast<int>(ls) + static_cast<int>(rs)));
	}
	else if (kid == core::NativeKernelId::kDivDec)
	{
		const int desired_scale = has_const_operand
			? std::max<int>(6, std::max<int>(ls, rs))
			: 16;
		const int max_scale = 18 + static_cast<int>(ls) - static_cast<int>(rs);
		out_scale = static_cast<int8_t>(std::max(0, std::min(desired_scale, max_scale)));
	}
	const int li = std::max<int>(0, static_cast<int>(lp) - static_cast<int>(ls));
	const int ri = std::max<int>(0, static_cast<int>(rp) - static_cast<int>(rs));
	int worst_prec = std::max(li, ri) + 1 + static_cast<int>(out_scale);
	if (kid == core::NativeKernelId::kMulDec)
		worst_prec = li + ri + static_cast<int>(out_scale);
	else if (kid == core::NativeKernelId::kDivDec)
		worst_prec = li + static_cast<int>(rs) + static_cast<int>(out_scale);
	else if (kid == core::NativeKernelId::kModDec)
		worst_prec = ri + static_cast<int>(out_scale);

	const uint8_t out_prec =
		(out_scale > 6 || lp > 18 || rp > 18 || worst_prec > 18) ? 38 : 18;
	return core::LogicalType::Decimal(out_prec, out_scale);
}

bool
TryResolveComparisonBinding(const std::string &op_symbol,
							core::LogicalType lhs_type,
							core::LogicalType rhs_type,
							SynthesizedBinaryBinding &out)
{
	out = SynthesizedBinaryBinding{};
	core::CmpKind kind = core::CmpKind::EQ;
	if (!SymbolToCmpKind(op_symbol, kind) || (!lhs_type.IsValid() && !rhs_type.IsValid()))
		return false;

	core::LogicalType common = PromoteIntTypes(lhs_type, rhs_type);
	if (!common.IsValid())
		return false;

	core::NativeKernelId kid = core::NativeKernelId::kNone;
	if ((lhs_type.IsSingleByteChar() || rhs_type.IsSingleByteChar()) &&
		lhs_type.IsStringLike() && rhs_type.IsStringLike() &&
		!(lhs_type.IsSingleByteChar() && rhs_type.IsSingleByteChar()))
	{
		common = lhs_type.IsSingleByteChar() ? rhs_type : lhs_type;
		const uint8_t eff_caps = lhs_type.capabilities & rhs_type.capabilities;
		common.capabilities = eff_caps;
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		if (eq_ne ? ((eff_caps & core::kCapByteHashEq) == 0)
				  : ((eff_caps & core::kCapByteOrderable) == 0))
			return false;
		if (lhs_type.IsSingleByteChar())
		{
			out.lhs_cast_kernel = core::NativeKernelId::kChar1ByteToStr;
			out.lhs_cast_type = common;
		}
		if (rhs_type.IsSingleByteChar())
		{
			out.rhs_cast_kernel = core::NativeKernelId::kChar1ByteToStr;
			out.rhs_cast_type = common;
		}
		kid = eq_ne ? core::NativeKernelId::kCmpStrEqNe : core::NativeKernelId::kCmpStrOrder;
	}
	else if (common.id == core::LogicalTypeId::BOOLEAN || common.IsSingleByteChar())
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpU8;
	}
	else if (common.id == core::LogicalTypeId::SMALLINT)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpI16;
	}
	else if (common.id == core::LogicalTypeId::INTEGER ||
			 common.id == core::LogicalTypeId::DATE)
	{
		if (lhs_type.IsValid() && rhs_type.IsValid() &&
			lhs_type.id != rhs_type.id &&
			(lhs_type.id == core::LogicalTypeId::BIGINT ||
			 rhs_type.id == core::LogicalTypeId::BIGINT))
		{
			common = core::LogicalType::Bigint();
			kid = core::NativeKernelId::kCmpI64;
		}
		else
		{
			kid = core::NativeKernelId::kCmpI32;
		}
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
	}
	else if (common.id == core::LogicalTypeId::BIGINT ||
			 common.id == core::LogicalTypeId::TIMESTAMP ||
			 common.id == core::LogicalTypeId::TIMESTAMPTZ ||
			 common.id == core::LogicalTypeId::TIME)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpI64;
	}
	else if (common.id == core::LogicalTypeId::UINTEGER)
	{
		kid = core::NativeKernelId::kCmpU32;
	}
	else if (common.id == core::LogicalTypeId::DECIMAL)
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = core::NativeKernelId::kCmpDec;
	}
	else if (common.IsFloatingPoint())
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;
		kid = (common.id == core::LogicalTypeId::REAL)
			? core::NativeKernelId::kCmpF32
			: core::NativeKernelId::kCmpF64;
	}
	else if (common.IsStringLike())
	{
		uint8_t eff_caps = common.capabilities;
		if (lhs_type.IsStringLike()) eff_caps &= lhs_type.capabilities;
		if (rhs_type.IsStringLike()) eff_caps &= rhs_type.capabilities;
		common.capabilities = eff_caps;
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		if (eq_ne ? ((eff_caps & core::kCapByteHashEq) == 0)
				  : ((eff_caps & core::kCapByteOrderable) == 0))
			return false;
		kid = eq_ne ? core::NativeKernelId::kCmpStrEqNe : core::NativeKernelId::kCmpStrOrder;
	}
	else if (common.id == core::LogicalTypeId::INTERVAL)
	{
		kid = core::NativeKernelId::kCmpInterval;
	}
	else if (common.id == core::LogicalTypeId::TIMETZ)
	{
		kid = core::NativeKernelId::kCmpTimetz;
	}
	else if (common.id == core::LogicalTypeId::UUID ||
			 common.id == core::LogicalTypeId::VARBINARY ||
			 common.id == core::LogicalTypeId::EXTERNAL)
	{
		const bool eq_ne = (kind == core::CmpKind::EQ || kind == core::CmpKind::NE ||
							kind == core::CmpKind::IS_DISTINCT || kind == core::CmpKind::IS_NOT_DISTINCT);
		if (eq_ne ? !common.SupportsByteHashEq() : !common.SupportsByteOrder())
			return false;
		if (common.id == core::LogicalTypeId::UUID ||
			common.id == core::LogicalTypeId::VARBINARY ||
			core::PhysicalTypeUsesStringBank(common.physical_type))
		{
			kid = eq_ne ? core::NativeKernelId::kCmpBytesEqNe : core::NativeKernelId::kCmpBytesOrder;
		}
		else
		{
			switch (common.StoragePhysicalType())
			{
				case core::PhysicalType::INT8:    kid = core::NativeKernelId::kCmpU8; break;
				case core::PhysicalType::INT16:   kid = core::NativeKernelId::kCmpI16; break;
				case core::PhysicalType::INT32:   kid = core::NativeKernelId::kCmpI32; break;
				case core::PhysicalType::UINT32:  kid = core::NativeKernelId::kCmpU32; break;
				case core::PhysicalType::INT64:   kid = core::NativeKernelId::kCmpI64; break;
				case core::PhysicalType::FLOAT32: kid = core::NativeKernelId::kCmpF32; break;
				case core::PhysicalType::FLOAT64: kid = core::NativeKernelId::kCmpF64; break;
				case core::PhysicalType::STRING:
					kid = eq_ne ? core::NativeKernelId::kCmpBytesEqNe : core::NativeKernelId::kCmpBytesOrder;
					break;
				default:
					break;
			}
		}
	}

	if (kid == core::NativeKernelId::kNone)
		return false;

	out.return_type = core::LogicalType::Boolean();
	out.bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, op_symbol, {common, common}, core::LogicalType::Boolean(),
		core::KernelBindData::Cmp(kind));
	return true;
}

bool
TryResolveBinaryArithBinding(const std::string &op_symbol,
							 core::LogicalType lhs_type,
							 core::LogicalType rhs_type,
							 bool has_const_operand,
							 SynthesizedBinaryBinding &out)
{
	out = SynthesizedBinaryBinding{};
	if (!lhs_type.IsValid() || !rhs_type.IsValid())
		return false;

	core::LogicalType common = PromoteIntTypes(lhs_type, rhs_type);
	core::NativeKernelId kid = core::NativeKernelId::kNone;

	if (common.id == core::LogicalTypeId::DECIMAL)
	{
		if (op_symbol == "+") kid = core::NativeKernelId::kAddDec;
		else if (op_symbol == "-") kid = core::NativeKernelId::kSubDec;
		else if (op_symbol == "*") kid = core::NativeKernelId::kMulDec;
		else if (op_symbol == "/") kid = core::NativeKernelId::kDivDec;
		else if (op_symbol == "%") kid = core::NativeKernelId::kModDec;
		if (kid == core::NativeKernelId::kNone)
			return false;

		auto integral_dec_type = [](core::LogicalType t) noexcept {
			switch (t.id)
			{
				case core::LogicalTypeId::BOOLEAN:
				case core::LogicalTypeId::TINYINT:
				case core::LogicalTypeId::SMALLINT:
					return core::LogicalType::Decimal(5, 0);
				case core::LogicalTypeId::INTEGER:
				case core::LogicalTypeId::UINTEGER:
					return core::LogicalType::Decimal(10, 0);
				default:
					return core::LogicalType::Decimal(18, 0);
			}
		};
		core::LogicalType eff_lhs = lhs_type;
		core::LogicalType eff_rhs = rhs_type;
		if (lhs_type.IsIntegral())
		{
			const core::LogicalType int_dec = integral_dec_type(lhs_type);
			out.lhs_cast_kernel = core::NativeKernelId::kCastIntToDec;
			out.lhs_cast_type = int_dec;
			eff_lhs = int_dec;
		}
		if (rhs_type.IsIntegral())
		{
			const core::LogicalType int_dec = integral_dec_type(rhs_type);
			out.rhs_cast_kernel = core::NativeKernelId::kCastIntToDec;
			out.rhs_cast_type = int_dec;
			eff_rhs = int_dec;
		}
		if (eff_lhs.id == core::LogicalTypeId::DECIMAL && eff_rhs.id == core::LogicalTypeId::DECIMAL)
		{
			common = ComputeDecimalBinaryResultType(kid, eff_lhs, eff_rhs, has_const_operand);
		}
	}
	else
	{
		if (TrySelectImplicitCastKernel(lhs_type, common, out.lhs_cast_kernel))
			out.lhs_cast_type = common;
		if (TrySelectImplicitCastKernel(rhs_type, common, out.rhs_cast_kernel))
			out.rhs_cast_type = common;

		if (common.id == core::LogicalTypeId::SMALLINT)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI16Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI16Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI16Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI16Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI16Checked;
		}
		else if (common.id == core::LogicalTypeId::INTEGER)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI32Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI32Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI32Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI32Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI32Checked;
		}
		else if (common.id == core::LogicalTypeId::BIGINT)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddI64Checked;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubI64Checked;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulI64Checked;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivI64Checked;
			else if (op_symbol == "%") kid = core::NativeKernelId::kModI64Checked;
		}
		else if (common.id == core::LogicalTypeId::REAL)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddF32;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubF32;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulF32;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivF32;
		}
		else if (common.id == core::LogicalTypeId::DOUBLE)
		{
			if (op_symbol == "+") kid = core::NativeKernelId::kAddF64;
			else if (op_symbol == "-") kid = core::NativeKernelId::kSubF64;
			else if (op_symbol == "*") kid = core::NativeKernelId::kMulF64;
			else if (op_symbol == "/") kid = core::NativeKernelId::kDivF64;
		}
	}

	if (kid == core::NativeKernelId::kNone)
		return false;

	out.return_type = common;
	out.bound_fn = core::FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, op_symbol, {common, common}, common);
	return true;
}

std::unique_ptr<BoundFunctionExpression>
MakeBoundComparison(const std::string &op_symbol,
					std::unique_ptr<Expression> lhs,
					std::unique_ptr<Expression> rhs)
{
	auto fn = std::make_unique<BoundFunctionExpression>(op_symbol);
	fn->return_type = core::LogicalType::Boolean();

	if (lhs && rhs && (lhs->return_type.IsValid() || rhs->return_type.IsValid()))
	{
		SynthesizedBinaryBinding binding{};
		if (TryResolveComparisonBinding(op_symbol, lhs->return_type, rhs->return_type, binding))
		{
			lhs = WrapWithCastKernel(std::move(lhs), binding.lhs_cast_kernel, binding.lhs_cast_type);
			rhs = WrapWithCastKernel(std::move(rhs), binding.rhs_cast_kernel, binding.rhs_cast_type);
			fn->bound_fn = std::move(binding.bound_fn);
		}
	}

	fn->children.push_back(std::move(lhs));
	fn->children.push_back(std::move(rhs));
	return fn;
}

std::unique_ptr<BoundFunctionExpression>
MakeBoundBinaryArith(const std::string &op_symbol,
					 std::unique_ptr<Expression> lhs,
					 std::unique_ptr<Expression> rhs)
{
	auto fn = std::make_unique<BoundFunctionExpression>(op_symbol);
	if (lhs && rhs && lhs->return_type.IsValid() && rhs->return_type.IsValid())
	{
		const bool has_const =
			ExpressionIsUnwrappedConstant(lhs.get()) ||
			ExpressionIsUnwrappedConstant(rhs.get());
		SynthesizedBinaryBinding binding{};
		if (TryResolveBinaryArithBinding(
				op_symbol, lhs->return_type, rhs->return_type, has_const, binding))
		{
			lhs = WrapWithCastKernel(std::move(lhs), binding.lhs_cast_kernel, binding.lhs_cast_type);
			rhs = WrapWithCastKernel(std::move(rhs), binding.rhs_cast_kernel, binding.rhs_cast_type);
			fn->return_type = binding.return_type;
			fn->bound_fn = std::move(binding.bound_fn);
		}
	}
	fn->children.push_back(std::move(lhs));
	fn->children.push_back(std::move(rhs));
	return fn;
}

}  // namespace yaap
