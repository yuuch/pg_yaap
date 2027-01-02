#include "optimizer/analysis/expression_identity.hpp"

#include "types/decimal.hpp"
#include "types/varnumeric_compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <utility>
#include <vector>

namespace yaap {

namespace {

void
AppendHexRaw(std::ostream &ss, const void *data, size_t len)
{
	static constexpr char kHex[] = "0123456789abcdef";
	const auto *p = static_cast<const uint8_t *>(data);
	for (size_t i = 0; i < len; ++i)
	{
		const uint8_t b = p[i];
		ss << kHex[(b >> 4) & 0x0f] << kHex[b & 0x0f];
	}
}

void
AppendHexBytes(std::ostream &ss, const std::vector<uint8_t> &bytes)
{
	AppendHexRaw(ss, bytes.data(), bytes.size());
}

void
AppendCanonicalLiteralKey(std::ostream &ss, const BoundConstantExpression &c)
{
	ss << "K:" << c.return_type.ExactToString() << ":" << c.Hash() << ":";
	if (c.IsNull())
	{
		ss << "NULL";
		return;
	}
	const core::Value &v = c.val;
	if (c.return_type.id == core::LogicalTypeId::DECIMAL &&
		(v.HasInt128() || v.HasInt64()))
	{
		const core::NumericWideInt w = v.HasInt128()
			? v.GetInt128()
			: core::DecimalWiden(v.GetInt64());
		uint64_t lo = static_cast<uint64_t>(static_cast<unsigned __int128>(w));
		uint64_t hi = static_cast<uint64_t>(static_cast<unsigned __int128>(w) >> 64);
		ss << "D:" << hi << ":" << lo;
		return;
	}
	if (v.HasInt128())
	{
		const unsigned __int128 u = static_cast<unsigned __int128>(v.GetInt128());
		const uint64_t lo = static_cast<uint64_t>(u);
		const uint64_t hi = static_cast<uint64_t>(u >> 64);
		ss << "I128:" << hi << ":" << lo;
		return;
	}
	if (v.HasInt64())
	{
		ss << "I64:" << v.GetInt64();
		return;
	}
	if (v.HasFloat64())
	{
		double d = v.GetFloat64();
		uint64_t bits = 0;
		if (std::isnan(d))
		{
			bits = UINT64_C(0x7ff8000000000000);
		}
		else
		{
			/* Preserve the sign bit of -0.0 vs +0.0 so sign-sensitive calls
			 * (e.g. atan2(x, -0.0) vs atan2(x, +0.0)) are never deduplicated. */
			std::memcpy(&bits, &d, sizeof(bits));
		}
		ss << "F64:" << bits;
		return;
	}
	if (c.return_type.id == core::LogicalTypeId::VARNUMERIC && v.HasRawBytes())
	{
		const auto &raw = v.GetRawBytes();
		const auto pv = core::varnumeric_detail::ParseVarNumericBytes(
			raw.data(), static_cast<uint32_t>(raw.size()));
		ss << "VN:" << static_cast<int>(pv.rank);
		if (pv.rank == 1 || pv.rank == -1)
		{
			ss << ":" << pv.weight << ":" << pv.ndigits << ":";
			for (int32_t i = 0; i < pv.ndigits; ++i)
			{
				if (i > 0)
					ss << ",";
				ss << core::varnumeric_detail::LoadDigitI16(pv.digits_bytes, i);
			}
		}
		return;
	}
	if (v.HasRawBytes())
	{
		const auto &raw = v.GetRawBytes();
		if (c.return_type.TrimsTrailingSpaces())
		{
			size_t len = raw.size();
			while (len > 0 && raw[len - 1] == ' ')
				--len;
			ss << "B:" << len << "#";
			AppendHexRaw(ss, raw.data(), len);
		}
		else
		{
			ss << "B:" << raw.size() << "#";
			AppendHexRaw(ss, raw.data(), raw.size());
		}
		return;
	}
	ss << "T:" << c.Text().size() << "#" << c.Text();
}

std::string
SerializeExpressionInScope(const Expression *expression,
						   std::vector<size_t> &let_scope)
{
	if (expression == nullptr)
		return "<null>";

	std::stringstream ss;
	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *column = static_cast<const BoundColumnRefExpression *>(expression);
			for (size_t d = 0; d < let_scope.size(); ++d)
			{
				if (let_scope[let_scope.size() - 1 - d] == column->binding.table_index.index)
				{
					ss << "let_arg(" << d << "." << column->binding.column_index.index << ")";
					return ss.str();
				}
			}
			ss << "col(" << column->binding.table_index.index << "."
			   << column->binding.column_index.index << ")";
			break;
		}
		case ExpressionType::BOUND_CONSTANT: {
			const auto *constant = static_cast<const BoundConstantExpression *>(expression);
			ss << "const(" << (constant->IsNull() ? "NULL" : constant->Text()) << ")";
			break;
		}
		case ExpressionType::BOUND_SQL_VALUE: {
			const auto *sv = static_cast<const BoundSqlValueExpression *>(expression);
			ss << "sqlval(" << sv->name << ")";
			break;
		}
		case ExpressionType::BOUND_PARAM: {
			const auto *p = static_cast<const BoundParamExpression *>(expression);
			ss << "param(" << p->param_id << ":"
			   << p->type_tag << ":" << p->typmod << ":" << p->collation_tag << ")";
			break;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			ss << "fn(" << function->function_name << ":";
			for (size_t i = 0; i < function->children.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(function->children[i].get(), let_scope);
			}
			if (function->filter_expr)
				ss << ":filter=" << SerializeExpressionInScope(function->filter_expr.get(), let_scope);
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
			ss << "agg(" << aggregate->function_name << ":"
			   << (aggregate->is_distinct ? "D:" : "A:")
			   << (aggregate->is_ordered_set ? "O:" : "")
			   << (aggregate->distinct_keep_nulls ? "N:" : "");
			for (size_t i = 0; i < aggregate->children.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(aggregate->children[i].get(), let_scope);
			}
			if (aggregate->filter_expr)
				ss << ":filter=" << SerializeExpressionInScope(aggregate->filter_expr.get(), let_scope);
			for (const auto &ok : aggregate->order_by)
			{
				ss << ":ord(" << (ok.ascending ? "A" : "D") << (ok.nulls_first ? "F" : "L")
				   << "," << ok.collation_tag << ")="
				   << SerializeExpressionInScope(ok.expr.get(), let_scope);
			}
			for (const auto &da : aggregate->direct_args)
				ss << ":dir=" << SerializeExpressionInScope(da.get(), let_scope);
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			ss << "conj:" << static_cast<int>(conjunction->conjunction_kind) << "(";
			for (size_t i = 0; i < conjunction->children.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(conjunction->children[i].get(), let_scope);
			}
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
			ss << "subquery(" << subquery->KindName() << ":";
			for (size_t i = 0; i < subquery->children.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(subquery->children[i].get(), let_scope);
			}
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_LET: {
			const auto *let = static_cast<const BoundLetExpression *>(expression);
			ss << "let(";
			for (size_t i = 0; i < let->bindings.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(let->bindings[i].get(), let_scope);
			}
			let_scope.push_back(let->let_table_index.index);
			ss << "=>" << SerializeExpressionInScope(let->body.get(), let_scope) << ")";
			let_scope.pop_back();
			break;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			ss << "case(";
			for (size_t i = 0; i < c->case_checks.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << SerializeExpressionInScope(c->case_checks[i].when_expr.get(), let_scope)
				   << "->"
				   << SerializeExpressionInScope(c->case_checks[i].then_expr.get(), let_scope);
			}
			if (c->else_expr)
				ss << ",else->" << SerializeExpressionInScope(c->else_expr.get(), let_scope);
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expression);
			ss << "cast:" << cast->return_type.ToString() << "("
			   << SerializeExpressionInScope(cast->child.get(), let_scope) << ")";
			break;
		}
		default:
			ss << "opaque";
			break;
	}
	return ss.str();
}

}  // namespace

std::string
SerializeExpression(const Expression *expression)
{
	std::vector<size_t> let_scope;
	return SerializeExpressionInScope(expression, let_scope);
}

std::string
CanonicalizeExpr(const Expression *expr,
				 const std::map<size_t, size_t> &table_to_canon,
				 bool &ok)
{
	if (expr == nullptr)
	{
		ok = false;
		return {};
	}
	std::stringstream ss;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			auto it = table_to_canon.find(col->binding.table_index.index);
			if (it == table_to_canon.end())
			{
				ok = false;
				return {};
			}
			ss << "C:" << it->second << "." << col->binding.column_index.index
			   << ":" << col->return_type.ExactToString();
			break;
		}
		case ExpressionType::BOUND_CONSTANT: {
			AppendCanonicalLiteralKey(ss, *static_cast<const BoundConstantExpression *>(expr));
			break;
		}
		case ExpressionType::BOUND_SQL_VALUE: {
			const auto *sv = static_cast<const BoundSqlValueExpression *>(expr);
			ss << "SV:" << sv->op_tag << ":" << sv->type_tag << ":" << sv->typmod << ":"
			   << sv->name << ":" << sv->Hash();
			break;
		}
		case ExpressionType::BOUND_PARAM: {
			const auto *p = static_cast<const BoundParamExpression *>(expr);
			ss << "P:" << p->param_id << ":"
			   << p->type_tag << ":" << p->typmod << ":" << p->collation_tag << ":" << p->Hash();
			break;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
			{
				ok = false;
				return {};
			}
			std::vector<std::string> args;
			args.reserve(fn->children.size());
			for (const auto &ch : fn->children)
			{
				args.push_back(CanonicalizeExpr(ch.get(), table_to_canon, ok));
				if (!ok)
					return {};
			}
			if ((!fn->bound_fn.IsValid() || fn->bound_fn.IsNative()) &&
				(fn->function_name == "=" || fn->function_name == "<>" ||
				 fn->function_name == "+" || fn->function_name == "*") &&
				args.size() == 2 && fn->children.size() == 2 &&
				fn->children[0] && fn->children[1] &&
				fn->children[0]->return_type.ExactEquals(fn->children[1]->return_type) &&
				args[1] < args[0])
			{
				std::swap(args[0], args[1]);
			}
			ss << "F:" << fn->function_name << ":"
			   << static_cast<unsigned>(fn->bound_fn.provider) << ":"
			   << fn->bound_fn.kernel_hash << ":"
			   << fn->bound_fn.bind_data.Hash() << ":";
			AppendHexBytes(ss, fn->bound_fn.host_payload);
			ss << ":" << fn->winref << ":"
			   << fn->return_type.ExactToString() << "(";
			for (size_t i = 0; i < args.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << args[i];
			}
			if (fn->filter_expr)
			{
				ss << ";F=" << CanonicalizeExpr(fn->filter_expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			ss << "CASE:" << c->return_type.ExactToString() << "(";
			for (size_t i = 0; i < c->case_checks.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << CanonicalizeExpr(c->case_checks[i].when_expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
				ss << "->";
				ss << CanonicalizeExpr(c->case_checks[i].then_expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			if (c->else_expr)
			{
				ss << ",E:" << CanonicalizeExpr(c->else_expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (cast->bound_fn.IsValid() && !cast->bound_fn.properties.deterministic)
			{
				ok = false;
				return {};
			}
			ss << "CAST:" << cast->return_type.ExactToString() << ":"
			   << (cast->try_cast ? 1 : 0) << ":"
			   << static_cast<unsigned>(cast->bound_fn.provider) << ":"
			   << cast->bound_fn.kernel_hash << ":"
			   << cast->bound_fn.bind_data.Hash() << ":";
			AppendHexBytes(ss, cast->bound_fn.host_payload);
			ss << "(" << CanonicalizeExpr(cast->child.get(), table_to_canon, ok) << ")";
			if (!ok)
				return {};
			break;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			ss << "A:" << agg->function_name << ":" << agg->bound_agg.Hash() << ":"
			   << agg->return_type.ExactToString() << ":"
			   << (agg->is_distinct ? "D" : "A")
			   << (agg->is_ordered_set ? ":O" : "")
			   << (agg->distinct_keep_nulls ? ":N" : "") << "(";
			for (size_t i = 0; i < agg->children.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << CanonicalizeExpr(agg->children[i].get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			if (agg->filter_expr)
			{
				ss << ";F=" << CanonicalizeExpr(agg->filter_expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			for (const auto &ord : agg->order_by)
			{
				ss << ";OB(" << (ord.ascending ? "A" : "D") << (ord.nulls_first ? "F" : "L")
				   << "," << ord.collation_tag << "," << (ord.byte_orderable ? "B" : "C") << ")="
				   << CanonicalizeExpr(ord.expr.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			for (const auto &da : agg->direct_args)
			{
				ss << ";DA=" << CanonicalizeExpr(da.get(), table_to_canon, ok);
				if (!ok)
					return {};
			}
			ss << ")";
			break;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			std::vector<std::string> parts;
			parts.reserve(conj->children.size());
			for (const auto &ch : conj->children)
			{
				parts.push_back(CanonicalizeExpr(ch.get(), table_to_canon, ok));
				if (!ok)
					return {};
			}
			if (conj->conjunction_kind == ConjunctionKind::AND ||
				conj->conjunction_kind == ConjunctionKind::OR)
			{
				std::sort(parts.begin(), parts.end());
			}
			ss << "B:" << static_cast<int>(conj->conjunction_kind) << "(";
			for (size_t i = 0; i < parts.size(); ++i)
			{
				if (i > 0)
					ss << ",";
				ss << parts[i];
			}
			ss << ")";
			break;
		}
		default:
			ok = false;
			return {};
	}
	return ss.str();
}

std::string
CanonicalSingleGetFilterKey(const Expression *expr, size_t get_table_index, bool &ok)
{
	const std::map<size_t, size_t> single_table_map{{get_table_index, 0}};
	return CanonicalizeExpr(expr, single_table_map, ok);
}

bool
SameLogicalGetFilters(const LogicalGet &a, const LogicalGet &b)
{
	if (a.relid != b.relid ||
		a.is_partitioned != b.is_partitioned ||
		a.partitions.size() != b.partitions.size() ||
		a.filters.size() != b.filters.size() ||
		a.tablesample.method != TableSampleMethod::NONE ||
		b.tablesample.method != TableSampleMethod::NONE)
	{
		return false;
	}
	if (a.is_partitioned)
	{
		std::vector<uint32_t> pa;
		std::vector<uint32_t> pb;
		pa.reserve(a.partitions.size());
		pb.reserve(b.partitions.size());
		for (const auto &p : a.partitions)
			pa.push_back(p.relid);
		for (const auto &p : b.partitions)
			pb.push_back(p.relid);
		std::sort(pa.begin(), pa.end());
		std::sort(pb.begin(), pb.end());
		if (pa != pb)
			return false;
	}
	std::vector<std::string> fa;
	std::vector<std::string> fb;
	fa.reserve(a.filters.size());
	fb.reserve(b.filters.size());
	for (const auto &f : a.filters)
	{
		bool ok = true;
		fa.push_back(CanonicalSingleGetFilterKey(f.get(), a.table_index.index, ok));
		if (!ok)
			return false;
	}
	for (const auto &f : b.filters)
	{
		bool ok = true;
		fb.push_back(CanonicalSingleGetFilterKey(f.get(), b.table_index.index, ok));
		if (!ok)
			return false;
	}
	std::sort(fa.begin(), fa.end());
	std::sort(fb.begin(), fb.end());
	return fa == fb;
}

std::unique_ptr<Expression>
CloneSemanticKeyExpression(const Expression *expr)
{
	if (expr == nullptr)
		return nullptr;
	switch (expr->type)
	{
		case ExpressionType::BOUND_SUBQUERY:
		{
			const auto *sub = static_cast<const BoundSubqueryExpression *>(expr);
			auto copy = std::make_unique<BoundSubqueryExpression>(sub->subquery_kind);
			copy->return_type = sub->return_type;
			copy->subplan_semantic_key = sub->subplan_semantic_key;
			copy->inner_output_bindings = sub->inner_output_bindings;
			if (sub->empty_array_const != nullptr)
				copy->empty_array_const = sub->empty_array_const->Clone();
			copy->children.reserve(sub->children.size());
			for (const auto &ch : sub->children)
				copy->children.push_back(CloneSemanticKeyExpression(ch.get()));
			return copy;
		}
		case ExpressionType::BOUND_LET:
		{
			const auto *let = static_cast<const BoundLetExpression *>(expr);
			std::vector<std::unique_ptr<Expression>> bindings_copy;
			bindings_copy.reserve(let->bindings.size());
			for (const auto &b : let->bindings)
				bindings_copy.push_back(CloneSemanticKeyExpression(b.get()));
			return std::make_unique<BoundLetExpression>(
				let->let_table_index,
				std::move(bindings_copy),
				CloneSemanticKeyExpression(let->body.get()),
				let->return_type);
		}
		case ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			auto copy = fn->CloneHeader();
			copy->children.reserve(fn->children.size());
			for (const auto &ch : fn->children)
				copy->children.push_back(CloneSemanticKeyExpression(ch.get()));
			if (fn->filter_expr)
				copy->filter_expr = CloneSemanticKeyExpression(fn->filter_expr.get());
			return copy;
		}
		case ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const BoundAggregateExpression *>(expr);
			auto copy = agg->CloneHeader();
			copy->children.reserve(agg->children.size());
			for (const auto &ch : agg->children)
				copy->children.push_back(CloneSemanticKeyExpression(ch.get()));
			if (agg->filter_expr)
				copy->filter_expr = CloneSemanticKeyExpression(agg->filter_expr.get());
			copy->order_by.reserve(agg->order_by.size());
			for (const auto &ok : agg->order_by)
			{
				copy->order_by.push_back(AggregateOrderKey{
					CloneSemanticKeyExpression(ok.expr.get()),
					ok.ascending,
					ok.nulls_first,
					ok.collation_tag,
					ok.byte_orderable});
			}
			copy->direct_args.reserve(agg->direct_args.size());
			for (const auto &da : agg->direct_args)
				copy->direct_args.push_back(CloneSemanticKeyExpression(da.get()));
			return copy;
		}
		case ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			auto copy = std::make_unique<BoundConjunctionExpression>(conj->conjunction_kind);
			copy->return_type = conj->return_type;
			copy->children.reserve(conj->children.size());
			for (const auto &ch : conj->children)
				copy->children.push_back(CloneSemanticKeyExpression(ch.get()));
			return copy;
		}
		case ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			auto copy = std::make_unique<BoundCaseExpression>(c->return_type);
			copy->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				CaseCheck cc;
				cc.when_expr = CloneSemanticKeyExpression(chk.when_expr.get());
				cc.then_expr = CloneSemanticKeyExpression(chk.then_expr.get());
				copy->case_checks.push_back(std::move(cc));
			}
			if (c->else_expr)
				copy->else_expr = CloneSemanticKeyExpression(c->else_expr.get());
			return copy;
		}
		case ExpressionType::BOUND_CAST:
		{
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			return std::make_unique<BoundCastExpression>(
				CloneSemanticKeyExpression(cast->child.get()),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		default:
			return expr->Copy();
	}
}

}  // namespace yaap
