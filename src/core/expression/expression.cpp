#include "expression/expression.hpp"
#include "functions/function_registry.hpp"
#include "functions/host_runtime_bridge.hpp"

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
	{
		const core::LogicalType dec = (a.id == core::LogicalTypeId::DECIMAL) ? a : b;
		const core::LogicalType other = (a.id == core::LogicalTypeId::DECIMAL) ? b : a;
		if (other.IsIntegral())
		{
			int int_digits = 19;
			switch (other.id)
			{
				case core::LogicalTypeId::BOOLEAN:
				case core::LogicalTypeId::TINYINT:
					int_digits = 3;
					break;
				case core::LogicalTypeId::SMALLINT:
					int_digits = 5;
					break;
				case core::LogicalTypeId::INTEGER:
				case core::LogicalTypeId::UINTEGER:
					int_digits = 10;
					break;
				default:
					int_digits = 19;
					break;
			}
			const int scale = std::max<int>(0, dec.scale);
			const int needed_prec = std::min<int>(38, std::max<int>(dec.precision, int_digits + scale));
			if (needed_prec > dec.precision)
				return core::LogicalType::Decimal(needed_prec, scale);
		}
		return dec;
	}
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
			ok.collation_tag,
			ok.byte_orderable});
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
			order_by[i].byte_orderable != o.order_by[i].byte_orderable ||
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
		HashMix(h, static_cast<uint64_t>((ok.ascending ? 1 : 0) | (ok.nulls_first ? 2 : 0) |
										 (ok.byte_orderable ? 4 : 0)));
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

namespace {

bool
EqualsExprInScope(
	const Expression *a,
	const Expression *b,
	std::vector<std::pair<size_t, size_t>> &let_pairs,
	const std::vector<std::pair<ColumnBinding, ColumnBinding>> *col_pairs)
{
	if (a == b)
		return true;
	if (a == nullptr || b == nullptr || a->type != b->type)
		return false;
	if (let_pairs.empty() && (col_pairs == nullptr || col_pairs->empty()))
		return a->Equals(*b);

	switch (a->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto *ca = static_cast<const BoundColumnRefExpression *>(a);
			const auto *cb = static_cast<const BoundColumnRefExpression *>(b);
			for (auto it = let_pairs.rbegin(); it != let_pairs.rend(); ++it)
			{
				const bool match_a = (ca->binding.table_index.index == it->first);
				const bool match_b = (cb->binding.table_index.index == it->second);
				if (match_a || match_b)
				{
					return match_a && match_b &&
						   ca->binding.column_index.index == cb->binding.column_index.index &&
						   ca->return_type.ExactEquals(cb->return_type);
				}
			}
			if (col_pairs != nullptr)
			{
				for (const auto &cp : *col_pairs)
				{
					const bool match_a = (ca->binding == cp.first);
					const bool match_b = (cb->binding == cp.second);
					if (match_a || match_b)
					{
						return match_a && match_b &&
							   ca->return_type.ExactEquals(cb->return_type);
					}
				}
			}
			return ca->Equals(*cb);
		}
		case ExpressionType::BOUND_LET:
		{
			const auto *la = static_cast<const BoundLetExpression *>(a);
			const auto *lb = static_cast<const BoundLetExpression *>(b);
			if (!la->return_type.ExactEquals(lb->return_type) ||
				la->bindings.size() != lb->bindings.size())
				return false;
			for (size_t i = 0; i < la->bindings.size(); ++i)
			{
				if (!EqualsExprInScope(la->bindings[i].get(), lb->bindings[i].get(), let_pairs, col_pairs))
					return false;
			}
			let_pairs.emplace_back(la->let_table_index.index, lb->let_table_index.index);
			const bool body_eq =
				EqualsExprInScope(la->body.get(), lb->body.get(), let_pairs, col_pairs);
			let_pairs.pop_back();
			return body_eq;
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *fa = static_cast<const BoundFunctionExpression *>(a);
			const auto *fb = static_cast<const BoundFunctionExpression *>(b);
			if (fa->function_name != fb->function_name ||
				fa->winref != fb->winref ||
				!fa->return_type.ExactEquals(fb->return_type) ||
				!BoundFunctionsEqual(fa->bound_fn, fb->bound_fn) ||
				fa->children.size() != fb->children.size() ||
				!EqualsExprInScope(fa->filter_expr.get(), fb->filter_expr.get(), let_pairs, col_pairs))
				return false;
			for (size_t i = 0; i < fa->children.size(); ++i)
			{
				if (!EqualsExprInScope(fa->children[i].get(), fb->children[i].get(), let_pairs, col_pairs))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *aa = static_cast<const BoundAggregateExpression *>(a);
			const auto *ab = static_cast<const BoundAggregateExpression *>(b);
			if (aa->function_name != ab->function_name ||
				!aa->bound_agg.Equals(ab->bound_agg) ||
				aa->is_distinct != ab->is_distinct ||
				aa->is_ordered_set != ab->is_ordered_set ||
				aa->distinct_keep_nulls != ab->distinct_keep_nulls ||
				!aa->return_type.ExactEquals(ab->return_type) ||
				aa->children.size() != ab->children.size() ||
				aa->order_by.size() != ab->order_by.size() ||
				aa->direct_args.size() != ab->direct_args.size() ||
				!EqualsExprInScope(aa->filter_expr.get(), ab->filter_expr.get(), let_pairs, col_pairs))
				return false;
			for (size_t i = 0; i < aa->children.size(); ++i)
			{
				if (!EqualsExprInScope(aa->children[i].get(), ab->children[i].get(), let_pairs, col_pairs))
					return false;
			}
			for (size_t i = 0; i < aa->order_by.size(); ++i)
			{
				if (aa->order_by[i].ascending != ab->order_by[i].ascending ||
					aa->order_by[i].nulls_first != ab->order_by[i].nulls_first ||
					aa->order_by[i].collation_tag != ab->order_by[i].collation_tag ||
					aa->order_by[i].byte_orderable != ab->order_by[i].byte_orderable ||
					!EqualsExprInScope(aa->order_by[i].expr.get(), ab->order_by[i].expr.get(), let_pairs, col_pairs))
					return false;
			}
			for (size_t i = 0; i < aa->direct_args.size(); ++i)
			{
				if (!EqualsExprInScope(aa->direct_args[i].get(), ab->direct_args[i].get(), let_pairs, col_pairs))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *ca = static_cast<const BoundConjunctionExpression *>(a);
			const auto *cb = static_cast<const BoundConjunctionExpression *>(b);
			if (ca->conjunction_kind != cb->conjunction_kind ||
				!ca->return_type.ExactEquals(cb->return_type) ||
				ca->children.size() != cb->children.size())
				return false;
			for (size_t i = 0; i < ca->children.size(); ++i)
			{
				if (!EqualsExprInScope(ca->children[i].get(), cb->children[i].get(), let_pairs, col_pairs))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *ca = static_cast<const BoundCaseExpression *>(a);
			const auto *cb = static_cast<const BoundCaseExpression *>(b);
			if (!ca->return_type.ExactEquals(cb->return_type) ||
				ca->case_checks.size() != cb->case_checks.size())
				return false;
			for (size_t i = 0; i < ca->case_checks.size(); ++i)
			{
				if (!EqualsExprInScope(
						ca->case_checks[i].when_expr.get(), cb->case_checks[i].when_expr.get(), let_pairs, col_pairs) ||
					!EqualsExprInScope(
						ca->case_checks[i].then_expr.get(), cb->case_checks[i].then_expr.get(), let_pairs, col_pairs))
					return false;
			}
			return EqualsExprInScope(ca->else_expr.get(), cb->else_expr.get(), let_pairs, col_pairs);
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *ca = static_cast<const BoundCastExpression *>(a);
			const auto *cb = static_cast<const BoundCastExpression *>(b);
			if (!ca->return_type.ExactEquals(cb->return_type) ||
				ca->try_cast != cb->try_cast ||
				!BoundFunctionsEqual(ca->bound_fn, cb->bound_fn))
				return false;
			return EqualsExprInScope(ca->child.get(), cb->child.get(), let_pairs, col_pairs);
		}
		default:
			return a->Equals(*b);
	}
}

uint64_t
HashExprInScope(
	const Expression *expr,
	std::vector<size_t> &let_stack,
	const std::vector<ColumnBinding> *bound_cols) noexcept
{
	if (expr == nullptr)
		return 0ULL;
	if (let_stack.empty() && (bound_cols == nullptr || bound_cols->empty()))
		return expr->Hash();

	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		{
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			for (size_t depth = 0; depth < let_stack.size(); ++depth)
			{
				if (col->binding.table_index.index == let_stack[let_stack.size() - 1 - depth])
				{
					uint64_t h = 14695981039346656037ULL;
					HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_COLUMN_REF));
					HashMix(h, 0x4c45545f53434f50ULL);
					HashMix(h, static_cast<uint64_t>(depth));
					HashMix(h, static_cast<uint64_t>(col->binding.column_index.index));
					HashLogicalType(h, col->return_type);
					return h;
				}
			}
			if (bound_cols != nullptr)
			{
				for (size_t idx = 0; idx < bound_cols->size(); ++idx)
				{
					if (col->binding == (*bound_cols)[idx])
					{
						uint64_t h = 14695981039346656037ULL;
						HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_COLUMN_REF));
						HashMix(h, 0x535542515f4f5554ULL);
						HashMix(h, static_cast<uint64_t>(idx));
						HashLogicalType(h, col->return_type);
						return h;
					}
				}
			}
			return col->Hash();
		}
		case ExpressionType::BOUND_LET:
		{
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_LET));
			HashLogicalType(h, let->return_type);
			HashMix(h, static_cast<uint64_t>(let->bindings.size()));
			for (const auto &b : let->bindings)
				HashMix(h, HashExprInScope(b.get(), let_stack, bound_cols));
			let_stack.push_back(let->let_table_index.index);
			HashMix(h, HashExprInScope(let->body.get(), let_stack, bound_cols));
			let_stack.pop_back();
			return h;
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_FUNCTION));
			HashString(h, fn->function_name);
			HashMix(h, static_cast<uint64_t>(fn->winref));
			HashLogicalType(h, fn->return_type);
			HashMix(h, HashBoundFunction(fn->bound_fn));
			HashMix(h, static_cast<uint64_t>(fn->children.size()));
			for (const auto &ch : fn->children)
				HashMix(h, HashExprInScope(ch.get(), let_stack, bound_cols));
			HashMix(h, HashExprInScope(fn->filter_expr.get(), let_stack, bound_cols));
			return h;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_AGGREGATE));
			HashString(h, agg->function_name);
			HashMix(h, agg->bound_agg.Hash());
			HashMix(h, static_cast<uint64_t>(agg->is_distinct ? 1 : 0));
			HashMix(h, static_cast<uint64_t>(agg->is_ordered_set ? 1 : 0));
			HashMix(h, static_cast<uint64_t>(agg->distinct_keep_nulls ? 1 : 0));
			HashLogicalType(h, agg->return_type);
			HashMix(h, static_cast<uint64_t>(agg->children.size()));
			for (const auto &ch : agg->children)
				HashMix(h, HashExprInScope(ch.get(), let_stack, bound_cols));
			HashMix(h, HashExprInScope(agg->filter_expr.get(), let_stack, bound_cols));
			HashMix(h, static_cast<uint64_t>(agg->order_by.size()));
			for (const auto &ok : agg->order_by)
			{
				HashMix(h, HashExprInScope(ok.expr.get(), let_stack, bound_cols));
				HashMix(h, static_cast<uint64_t>(
					(ok.ascending ? 1 : 0) | (ok.nulls_first ? 2 : 0) | (ok.byte_orderable ? 4 : 0)));
				HashMix(h, static_cast<uint64_t>(ok.collation_tag));
			}
			HashMix(h, static_cast<uint64_t>(agg->direct_args.size()));
			for (const auto &da : agg->direct_args)
				HashMix(h, HashExprInScope(da.get(), let_stack, bound_cols));
			return h;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CONJUNCTION));
			HashMix(h, static_cast<uint64_t>(conj->conjunction_kind));
			HashLogicalType(h, conj->return_type);
			HashMix(h, static_cast<uint64_t>(conj->children.size()));
			for (const auto &ch : conj->children)
				HashMix(h, HashExprInScope(ch.get(), let_stack, bound_cols));
			return h;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CASE));
			HashLogicalType(h, c->return_type);
			HashMix(h, static_cast<uint64_t>(c->case_checks.size()));
			for (const auto &chk : c->case_checks)
			{
				HashMix(h, HashExprInScope(chk.when_expr.get(), let_stack, bound_cols));
				HashMix(h, HashExprInScope(chk.then_expr.get(), let_stack, bound_cols));
			}
			HashMix(h, HashExprInScope(c->else_expr.get(), let_stack, bound_cols));
			return h;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			uint64_t h = 14695981039346656037ULL;
			HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_CAST));
			HashLogicalType(h, cast->return_type);
			HashMix(h, static_cast<uint64_t>(cast->try_cast ? 1 : 0));
			HashMix(h, HashBoundFunction(cast->bound_fn));
			HashMix(h, HashExprInScope(cast->child.get(), let_stack, bound_cols));
			return h;
		}
		default:
			return expr->Hash();
	}
}

}  // namespace

std::unique_ptr<Expression>
BoundLetExpression::Copy() const
{
	std::vector<std::unique_ptr<Expression>> copied_bindings;
	copied_bindings.reserve(bindings.size());
	for (const auto &b : bindings)
		copied_bindings.push_back(b ? b->Copy() : nullptr);
	return std::make_unique<BoundLetExpression>(
		let_table_index,
		std::move(copied_bindings),
		body ? body->Copy() : nullptr,
		return_type);
}

bool
BoundLetExpression::Equals(const Expression &other) const
{
	if (other.type != ExpressionType::BOUND_LET)
		return false;
	const auto &o = static_cast<const BoundLetExpression &>(other);
	if (!return_type.ExactEquals(o.return_type) ||
		bindings.size() != o.bindings.size())
		return false;
	for (size_t i = 0; i < bindings.size(); ++i)
	{
		if ((bindings[i] == nullptr) != (o.bindings[i] == nullptr))
			return false;
		if (bindings[i] && !bindings[i]->Equals(*o.bindings[i]))
			return false;
	}
	if ((body == nullptr) != (o.body == nullptr))
		return false;
	if (body == nullptr)
		return true;
	std::vector<std::pair<size_t, size_t>> let_pairs{{let_table_index.index, o.let_table_index.index}};
	return EqualsExprInScope(body.get(), o.body.get(), let_pairs, nullptr);
}

uint64_t
BoundLetExpression::Hash() const
{
	uint64_t h = 14695981039346656037ULL;
	HashMix(h, static_cast<uint64_t>(ExpressionType::BOUND_LET));
	HashLogicalType(h, return_type);
	HashMix(h, static_cast<uint64_t>(bindings.size()));
	for (const auto &b : bindings)
		HashMix(h, b ? b->Hash() : 0ULL);
	std::vector<size_t> let_stack{let_table_index.index};
	HashMix(h, HashExprInScope(body.get(), let_stack, nullptr));
	return h;
}

bool
ExpressionsAlphaEqual(
	const Expression *lhs,
	const Expression *rhs,
	const std::vector<std::pair<ColumnBinding, ColumnBinding>> &bound_col_pairs)
{
	std::vector<std::pair<size_t, size_t>> let_pairs;
	return EqualsExprInScope(lhs, rhs, let_pairs, &bound_col_pairs);
}

uint64_t
HashExpressionAlpha(
	const Expression *expr,
	const std::vector<ColumnBinding> &bound_cols)
{
	std::vector<size_t> let_stack;
	return HashExprInScope(expr, let_stack, &bound_cols);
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
	else if (common.id == core::LogicalTypeId::TINYINT ||
			 common.id == core::LogicalTypeId::SMALLINT)
	{
		common = core::LogicalType::Smallint();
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
	else if (common.id == core::LogicalTypeId::VARNUMERIC)
	{
		kid = core::NativeKernelId::kCmpVarNumeric;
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
					return core::LogicalType::Decimal(19, 0);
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

namespace core {

bool
IsBoundAggregateKernelNonThrowing(const yaap::BoundAggregateExpression &agg,
								  bool allow_single_table_i16_sum_i64) noexcept
{
	if (agg.bound_agg.is_generic_callback)
	{
		return agg.bound_agg.IsRegrCount() ||
			   agg.bound_agg.IsBoolAnd() ||
			   agg.bound_agg.IsBoolOr() ||
			   agg.bound_agg.IsBitwise() ||
			   agg.bound_agg.IsFloatMinMax();
	}
	bool agg_safe = agg.bound_agg.IsCountStar() ||
					agg.bound_agg.IsCount() ||
					agg.bound_agg.IsMin() ||
					agg.bound_agg.IsMax();
	if (!agg_safe && agg.children.size() == 1 && agg.children[0] != nullptr)
	{
		const auto &arg_lt = agg.children[0]->return_type;
		const auto &ret_lt = agg.return_type;
		const int max_ret_digits =
			(ret_lt.physical_type == PhysicalType::INT128) ? 38 : 18;
		if ((agg.bound_agg.IsSum() ||
			 agg.bound_agg.IsAvg() ||
			 agg.bound_agg.IsStddevSamp() ||
			 agg.bound_agg.IsStddevPop() ||
			 agg.bound_agg.IsVarSamp() ||
			 agg.bound_agg.IsVarPop()) &&
			ret_lt.id == LogicalTypeId::VARNUMERIC &&
			(arg_lt.id == LogicalTypeId::SMALLINT ||
			 arg_lt.id == LogicalTypeId::INTEGER ||
			 arg_lt.id == LogicalTypeId::BIGINT))
		{
			/* Arbitrary-precision VARNUMERIC over signed integers never overflows
			 * and has no NaN/Infinity inputs. */
			agg_safe = true;
		}
		else if ((agg.bound_agg.IsAvg() ||
			 agg.bound_agg.IsStddevSamp() ||
			 agg.bound_agg.IsStddevPop()) &&
			ret_lt.id == LogicalTypeId::DECIMAL &&
			ret_lt.scale >= 0)
		{
			/* DecimalAccum192 accumulates exact 192-bit sums (never overflowing
			 * for <= 2^61-1 rows of <= 128-bit inputs); stddev of values in
			 * [-M, M] is bounded by sqrt(2)*M (at most +1 integer digit). */
			const int extra_digit = agg.bound_agg.IsAvg() ? 0 : 1;
			if ((arg_lt.id == LogicalTypeId::SMALLINT ||
				 arg_lt.id == LogicalTypeId::INTEGER ||
				 arg_lt.id == LogicalTypeId::BIGINT) &&
				19 + extra_digit + static_cast<int>(ret_lt.scale) <= max_ret_digits)
			{
				agg_safe = true;
			}
			else if (arg_lt.id == LogicalTypeId::DECIMAL &&
					 !arg_lt.IsUnconstrainedDecimal() &&
					 arg_lt.precision >= 1 && arg_lt.precision <= 38 &&
					 arg_lt.scale >= 0 &&
					 static_cast<int>(arg_lt.precision) + extra_digit +
						 std::max(0, static_cast<int>(ret_lt.scale) - static_cast<int>(arg_lt.scale)) <=
						 max_ret_digits)
			{
				agg_safe = true;
			}
		}
		else if (agg.bound_agg.IsSum())
		{
			if (allow_single_table_i16_sum_i64 &&
				arg_lt.id == LogicalTypeId::SMALLINT &&
				ret_lt.id == LogicalTypeId::BIGINT)
			{
				/* Single-table scan (<= ~2^37 tuples on PostgreSQL) of int16 (+/-32768)
				 * fits inside signed int64 (+/-9.22e18). */
				agg_safe = true;
			}
			else if (ret_lt.id == LogicalTypeId::DECIMAL &&
					 ret_lt.physical_type == PhysicalType::INT128 &&
					 ret_lt.scale >= 0)
			{
				/* 128-bit DECIMAL holds +/-1.70e38; up to 10^19 rows of 64-bit signed
				 * integers or constrained DECIMAL(p<=18, s) cannot overflow INT128. */
				if ((arg_lt.id == LogicalTypeId::SMALLINT ||
					 arg_lt.id == LogicalTypeId::INTEGER ||
					 arg_lt.id == LogicalTypeId::BIGINT) &&
					ret_lt.scale == 0)
				{
					agg_safe = true;
				}
				else if (arg_lt.id == LogicalTypeId::DECIMAL &&
						 !arg_lt.IsUnconstrainedDecimal() &&
						 arg_lt.precision >= 1 && arg_lt.precision <= 18 &&
						 ret_lt.scale == arg_lt.scale)
				{
					agg_safe = true;
				}
			}
		}
	}
	return agg_safe;
}

bool
IsGuaranteedNonThrowingExpr(const yaap::Expression *expr,
							bool allow_window_ref,
							bool allow_single_table_i16_sum_i64) noexcept
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_CONSTANT:
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
			return true;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			return true;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsGuaranteedNonThrowingExpr(chk.when_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64) ||
					!IsGuaranteedNonThrowingExpr(chk.then_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			}
			return IsGuaranteedNonThrowingExpr(c->else_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64);
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (!allow_window_ref && fn->winref != 0)
				return false;
			if (fn->bound_fn.provider != FunctionProviderKind::NATIVE)
			{
				if (fn->bound_fn.provider == FunctionProviderKind::HOST_ADAPTER &&
					fn->bound_fn.properties.leakproof &&
					!fn->bound_fn.properties.can_throw_on_active_row)
				{
					for (const auto &ch : fn->children)
						if (!IsGuaranteedNonThrowingExpr(ch.get(), allow_window_ref, allow_single_table_i16_sum_i64))
							return false;
					return IsGuaranteedNonThrowingExpr(fn->filter_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64);
				}
				return false;
			}
			switch (fn->bound_fn.native_kernel_id)
			{
				case NativeKernelId::kCmpU8:
				case NativeKernelId::kCmpI16:
				case NativeKernelId::kCmpI32:
				case NativeKernelId::kCmpI64:
				case NativeKernelId::kCmpU32:
				case NativeKernelId::kCmpDec:
				case NativeKernelId::kCmpF32:
				case NativeKernelId::kCmpF64:
				case NativeKernelId::kCmpStrEqNe:
				case NativeKernelId::kCmpStrOrder:
				case NativeKernelId::kCmpBytesEqNe:
				case NativeKernelId::kCmpInterval:
				case NativeKernelId::kCmpTimetz:
				case NativeKernelId::kInConstSet:
				case NativeKernelId::kBoolAnd:
				case NativeKernelId::kBoolOr:
				case NativeKernelId::kBoolNot:
				case NativeKernelId::kIsNull:
				case NativeKernelId::kIsNotNull:
				case NativeKernelId::kIsFalse:
				case NativeKernelId::kIsNotFalse:
				case NativeKernelId::kCoalesce:
				case NativeKernelId::kCopySlot:
					break;
				case NativeKernelId::kModI16Checked:
				case NativeKernelId::kModI32Checked:
				case NativeKernelId::kModI64Checked:
				{
					if (fn->children.size() != 2 || !fn->children[1] ||
						fn->children[1]->type != yaap::ExpressionType::BOUND_CONSTANT)
						return false;
					const auto *rhs = static_cast<const yaap::BoundConstantExpression *>(fn->children[1].get());
					if (rhs->IsNull() || !rhs->val.HasInt64() || rhs->val.GetInt64() == 0)
						return false;
					break;
				}
				case NativeKernelId::kStrLike:
				case NativeKernelId::kStrNotLike:
				case NativeKernelId::kStrILike:
				case NativeKernelId::kStrNotILike:
				{
					if (fn->children.size() != 2 || !fn->children[1] ||
						fn->children[1]->type != yaap::ExpressionType::BOUND_CONSTANT)
						return false;
					const auto *rhs =
						static_cast<const yaap::BoundConstantExpression *>(fn->children[1].get());
					if (!rhs->IsNull())
					{
						const std::string &raw_pat =
							rhs->val.HasRawBytes() ? rhs->val.GetRawBytes() : rhs->Text();
						size_t pat_len = raw_pat.size();
						if (fn->bound_fn.native_kernel_id == NativeKernelId::kStrILike ||
							fn->bound_fn.native_kernel_id == NativeKernelId::kStrNotILike)
						{
							const size_t nul_pos = raw_pat.find('\0');
							if (nul_pos != std::string::npos)
								pat_len = nul_pos;
						}
						size_t trailing_bs = 0;
						while (trailing_bs < pat_len &&
							   raw_pat[pat_len - 1 - trailing_bs] == '\\')
						{
							++trailing_bs;
						}
						if ((trailing_bs & 1u) != 0u)
							return false;
					}
					break;
				}
				default:
					return false;
			}
			for (const auto &ch : fn->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			return IsGuaranteedNonThrowingExpr(fn->filter_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64);
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			if (!cast->child ||
				!IsGuaranteedNonThrowingExpr(cast->child.get(), allow_window_ref, allow_single_table_i16_sum_i64))
				return false;
			if (cast->try_cast)
				return true;
			const auto &src = cast->child->return_type;
			const auto &dst = cast->return_type;
			if (!src.IsValid() || !dst.IsValid())
				return false;
			if (!cast->bound_fn.IsValid())
				return src.ExactEquals(dst);
			if (cast->bound_fn.provider != FunctionProviderKind::NATIVE)
				return false;
			switch (cast->bound_fn.native_kernel_id)
			{
				case NativeKernelId::kCopySlot:
				case NativeKernelId::kCastReinterpret:
				case NativeKernelId::kChar1ByteToStr:
					return true;
				case NativeKernelId::kCastIntToInt:
					if (src.id == LogicalTypeId::BOOLEAN ||
						dst.id == LogicalTypeId::BOOLEAN)
						return false;
					return src.IsSignedIntegral() && dst.IsSignedIntegral() &&
						   PhysicalTypeByteWidth(dst.physical_type) >=
							   PhysicalTypeByteWidth(src.physical_type);
				case NativeKernelId::kCastIntToDec:
				{
					if (!src.IsSignedIntegral() ||
						dst.id != LogicalTypeId::DECIMAL ||
						dst.scale < 0 ||
						(static_cast<int>(dst.precision) - static_cast<int>(dst.scale)) < 20)
						return false;
					if (cast->bound_fn.bind_data.kind == BindDataKind::NUMERIC_TYPMOD)
					{
						const int tp = static_cast<int>(cast->bound_fn.bind_data.AsNumericTypmodPrecision());
						const int ts = static_cast<int>(cast->bound_fn.bind_data.scale);
						const int src_digits = (src.id == LogicalTypeId::TINYINT) ? 3
											 : (src.id == LogicalTypeId::SMALLINT) ? 5
											 : (src.id == LogicalTypeId::INTEGER) ? 10
											 : 19;
						if ((tp - ts) < src_digits)
							return false;
					}
					return true;
				}
				case NativeKernelId::kCastDecToDec:
					if (src.id != LogicalTypeId::DECIMAL ||
						dst.id != LogicalTypeId::DECIMAL ||
						src.IsUnconstrainedDecimal() ||
						src.precision == 0 || dst.precision == 0)
						return false;
					if (cast->bound_fn.bind_data.kind == BindDataKind::NUMERIC_TYPMOD)
					{
						const int tp = static_cast<int>(cast->bound_fn.bind_data.AsNumericTypmodPrecision());
						const int ts = static_cast<int>(cast->bound_fn.bind_data.scale);
						if (ts < static_cast<int>(src.scale) ||
							(tp - ts) < (static_cast<int>(src.precision) - static_cast<int>(src.scale)))
							return false;
					}
					return dst.scale >= src.scale &&
						   (static_cast<int>(dst.precision) - static_cast<int>(dst.scale)) >=
							   (static_cast<int>(src.precision) - static_cast<int>(src.scale));
				default:
					return false;
			}
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			if (!IsBoundAggregateKernelNonThrowing(*agg, allow_single_table_i16_sum_i64))
				return false;
			for (const auto &ch : agg->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			if (!IsGuaranteedNonThrowingExpr(agg->filter_expr.get(), allow_window_ref, allow_single_table_i16_sum_i64))
				return false;
			for (const auto &ok : agg->order_by)
				if (!IsGuaranteedNonThrowingExpr(ok.expr.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			for (const auto &da : agg->direct_args)
				if (!IsGuaranteedNonThrowingExpr(da.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			return true;
		}
		case yaap::ExpressionType::BOUND_LET:
		{
			const auto *let = static_cast<const yaap::BoundLetExpression *>(expr);
			for (const auto &b : let->bindings)
				if (!IsGuaranteedNonThrowingExpr(b.get(), allow_window_ref, allow_single_table_i16_sum_i64))
					return false;
			return IsGuaranteedNonThrowingExpr(let->body.get(), allow_window_ref, allow_single_table_i16_sum_i64);
		}
		default:
			return false;
	}
}

bool
IsFusionSafeAggregateExpr(const yaap::BoundAggregateExpression *agg) noexcept
{
	if (!agg || agg->bound_agg.is_generic_callback ||
		agg->is_distinct || agg->is_ordered_set ||
		!agg->order_by.empty() || !agg->direct_args.empty())
		return false;
	return IsGuaranteedNonThrowingExpr(
		agg, /*allow_window_ref=*/false, /*allow_single_table_i16_sum_i64=*/true);
}

}  // namespace core

}  // namespace yaap
