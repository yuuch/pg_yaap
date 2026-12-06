extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "access/relation.h"
#include "catalog/pg_aggregate.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_class.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_operator.h"
#include "catalog/pg_proc.h"
#include "catalog/pg_type.h"
#include "mb/pg_wchar.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/parsenodes.h"
#include "nodes/primnodes.h"
#include "nodes/value.h"
#include "optimizer/optimizer.h"
#include "optimizer/plancat.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/fmgroids.h"
#include "utils/lsyscache.h"
#include "utils/numeric.h"
#include "utils/rel.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
#include "utils/typcache.h"
#include "utils/uuid.h"
#include "varatt.h"
}

#include "adapter/postgres/binding/query_binder.hpp"
#include "adapter/postgres/compat/pg_compat.h"
#include "adapter/postgres/functions/function_binder.hpp"
#include "adapter/postgres/types/pg_edge_codec.hpp"
#include "adapter/postgres/types/type_binder.hpp"
#include "executor/engine/core/types.hpp"
#include "functions/function_registry.hpp"
#include "types/decimal.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace yaap::adapter::postgres {

using yaap::core::BoundFunction;
using yaap::core::CmpKind;
using yaap::core::FunctionRegistry;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::NativeKernelId;
using yaap::core::PhysicalType;
using yaap::core::TypeRegistry;

namespace {

inline std::string
LookupProcNameStr(Oid fn_oid)
{
	char *nm = get_func_name(fn_oid);
	if (nm == nullptr)
		return "";
	std::string out(nm);
	pfree(nm);
	return out;
}

inline std::string
LookupOpNameStr(Oid opno)
{
	char *nm = get_opname(opno);
	if (nm == nullptr)
		return "";
	std::string out(nm);
	pfree(nm);
	return out;
}

inline std::unique_ptr<yaap::Expression>
CastOrAdoptType(std::unique_ptr<yaap::Expression> expr,
				const LogicalType &target,
				yaap::core::TypeRegistry &reg)
{
	if (!expr || !target.IsValid())
		return expr;
	if (!expr->return_type.IsValid() ||
		expr->return_type.id == LogicalTypeId::UNTYPED_NULL)
	{
		expr->return_type = target;
		if (expr->type == yaap::ExpressionType::BOUND_CONSTANT)
			static_cast<yaap::BoundConstantExpression *>(expr.get())->val.SetType(target);
		return expr;
	}
	if (expr->return_type.id == target.id &&
		expr->return_type.scale == target.scale)
		return expr;
	return FunctionBinder::MakeExplicitCast(std::move(expr), target, reg);
}

inline LogicalType
ReconcileUntypedDecimalBranches(const LogicalType &base_ret,
								const std::vector<const yaap::Expression *> &branches)
{
	if (base_ret.id != yaap::core::LogicalTypeId::DECIMAL)
		return base_ret;
	bool saw_dec = false;
	int8_t max_scale = 0;
	uint8_t max_prec = 0;
	for (const yaap::Expression *b : branches)
	{
		if (b != nullptr && b->return_type.id == yaap::core::LogicalTypeId::DECIMAL)
		{
			if (!saw_dec)
			{
				max_scale = b->return_type.scale;
				max_prec = b->return_type.precision;
				saw_dec = true;
			}
			else
			{
				max_scale = std::max(max_scale, b->return_type.scale);
				max_prec = std::max(max_prec, b->return_type.precision);
			}
		}
	}
	if (!saw_dec)
		return base_ret;
	const uint8_t out_prec = (max_scale > 6 || max_prec > 18) ? 38 : 18;
	return LogicalType::Decimal(out_prec, max_scale);
}

bool
TryFoldDateIntervalConst(const char *date_str,
						 const char *interval_str,
						 bool is_add,
						 Oid &out_type_oid,
						 Datum &out_datum)
{
	Oid result_oid = InvalidOid;
	Datum result_datum = (Datum) 0;
	bool ok = false;
	const char *volatile dstr = date_str;
	const char *volatile istr = interval_str;
	const bool volatile add_flag = is_add;

	PG_TRY();
	{
		Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char *>(dstr)));
		Datum iv = DirectFunctionCall3(interval_in,
									   CStringGetDatum(const_cast<char *>(istr)),
									   InvalidOid,
									   -1);
		/*
		 * The type of date +/- interval is timestamp whatever the value is.  A
		 * midnight result used to be folded to a date instead, and everything
		 * that goes by the operator's declared type read the day number as
		 * microseconds: `select date '2020-01-02' + interval '1 day'` printed
		 * `2000-01-01 00:00:00.007307`.
		 */
		result_oid = TIMESTAMPOID;
		result_datum = add_flag
			? DirectFunctionCall2(date_pl_interval, d, iv)
			: DirectFunctionCall2(date_mi_interval, d, iv);
		ok = true;
	}
	PG_CATCH();
	{
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	if (!ok)
		return false;
	out_type_oid = result_oid;
	out_datum = result_datum;
	return true;
}

bool
TryFoldDateIntConst(const char *date_str, int64_t days, bool is_add, Datum &out_datum)
{
	if (days < std::numeric_limits<int32_t>::min() ||
		days > std::numeric_limits<int32_t>::max())
		return false;
	const int64_t signed_delta = is_add ? days : -days;
	if (signed_delta < std::numeric_limits<int32_t>::min() ||
		signed_delta > std::numeric_limits<int32_t>::max())
		return false;

	Datum result_datum = (Datum) 0;
	bool ok = false;
	const int32 delta = static_cast<int32>(signed_delta);
	const char *volatile dstr = date_str;

	PG_TRY();
	{
		Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char *>(dstr)));
		result_datum = DirectFunctionCall2(date_pli, d, Int32GetDatum(delta));
		ok = true;
	}
	PG_CATCH();
	{
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	if (!ok)
		return false;
	out_datum = result_datum;
	return true;
}

bool
TryParsePositiveIntConstant(yaap::Expression *expr, int &out_value)
{
	const auto *constant = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (constant == nullptr || constant->IsNull())
		return false;
	if (constant->val.HasInt64())
	{
		const int64_t iv = constant->val.GetInt64();
		if (iv <= 0 || iv > std::numeric_limits<int>::max())
			return false;
		out_value = static_cast<int>(iv);
		return true;
	}
	char *end = nullptr;
	errno = 0;
	const std::string &txt = constant->Text();
	long parsed = std::strtol(txt.c_str(), &end, 10);
	if (errno != 0 || end == txt.c_str())
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max())
		return false;
	out_value = static_cast<int>(parsed);
	return true;
}

const yaap::BoundColumnRefExpression *
UnwrapPrefixBaseColumn(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return nullptr;
	if (const auto *column = dynamic_cast<const yaap::BoundColumnRefExpression *>(expr))
		return column;
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
		const NativeKernelId kid = cast->bound_fn.native_kernel_id;
		if (kid == NativeKernelId::kCastReinterpret || kid == NativeKernelId::kCastBpcharTrim)
			return UnwrapPrefixBaseColumn(cast->child.get());
		return nullptr;
	}
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->children.size() != 1)
		return nullptr;
	const bool transparent_cast =
		func->function_name == "text" ||
		func->function_name == "varchar" ||
		func->function_name == "bpchar" ||
		func->function_name == "char";
	if (!transparent_cast)
		return nullptr;
	return UnwrapPrefixBaseColumn(func->children[0].get());
}

bool
IsPrefixSliceExpr(const yaap::Expression *expr,
				  const yaap::BoundColumnRefExpression *&out_base,
				  int &out_len)
{
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->function_name != "prefix_slice" || func->children.size() != 2)
		return false;
	out_base = UnwrapPrefixBaseColumn(func->children[0].get());
	if (out_base == nullptr)
		return false;
	return TryParsePositiveIntConstant(func->children[1].get(), out_len);
}

bool
ExpressionContainsSubquery(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_SUBQUERY:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			for (const auto &c : fn->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			const auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(expr);
			for (const auto &c : conj->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			for (const auto &c : agg->children)
				if (ExpressionContainsSubquery(c.get()))
					return true;
			return false;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ExpressionContainsSubquery(chk.when_expr.get()) ||
					ExpressionContainsSubquery(chk.then_expr.get()))
					return true;
			}
			return ExpressionContainsSubquery(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExpressionContainsSubquery(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get());
		default:
			return false;
	}
}

std::unique_ptr<yaap::Expression>
BuildPrefixLikePredicate(const yaap::BoundColumnRefExpression &column,
						 const std::string &prefix)
{
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		NativeKernelId::kStrLike, "~~",
		{column.return_type, LogicalType::Varchar(0, LogicalType::kFullCaps)},
		LogicalType::Boolean());
	auto like = std::make_unique<yaap::BoundFunctionExpression>("~~", std::move(bf), LogicalType::Boolean());
	like->children.push_back(column.Clone());
	const std::string pat = prefix + "%";
	auto pat_c = std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Varchar(pat, LogicalType::Varchar(0, LogicalType::kFullCaps)));
	like->children.push_back(std::move(pat_c));
	return like;
}

bool
IsPrefixSliceFunc(const std::string &function_name, ::List *args)
{
	if (function_name != "substring" && function_name != "substr")
		return false;
	if (args == nullptr || list_length(args) != 3)
		return false;
	::Node *start_arg = static_cast<::Node *>(list_nth(args, 1));
	::Node *len_arg = static_cast<::Node *>(list_nth(args, 2));
	if (!IsA(start_arg, Const) || !IsA(len_arg, Const))
		return false;
	Const *start_const = reinterpret_cast<Const *>(start_arg);
	Const *len_const = reinterpret_cast<Const *>(len_arg);
	if (start_const->constisnull || len_const->constisnull)
		return false;
	return DatumGetInt32(start_const->constvalue) == 1 &&
		   DatumGetInt32(len_const->constvalue) > 0;
}

int
MapPGJoinType(::JoinType join_type)
{
	switch (join_type)
	{
		case ::JOIN_INNER: return yaap::JOIN_INNER;
		case ::JOIN_LEFT:  return yaap::JOIN_LEFT;
		case ::JOIN_FULL:  return yaap::JOIN_FULL;
		case ::JOIN_RIGHT: return yaap::JOIN_RIGHT;
		case ::JOIN_SEMI:  return yaap::JOIN_SEMI;
		case ::JOIN_ANTI:  return yaap::JOIN_ANTI;
		default:
			throw yaap::UnsupportedQueryException("Unsupported PostgreSQL join type");
	}
}

struct ProducedOutput {
	yaap::ColumnBinding binding;
	std::string name;
	std::string semantic_key;
	std::string table_name;
	bool has_source_binding = false;
	bool not_null = false;
	LogicalType logical_type = LogicalType::Invalid();
	yaap::ColumnBinding source_binding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
};

std::vector<yaap::ColumnBinding> CollectColumnBindings(yaap::Expression *expression,
													   const std::set<size_t> &allowed_tables);
void CollectColumnBindingsInternal(yaap::Expression *expression,
								   const std::set<size_t> &allowed_tables,
								   std::vector<yaap::ColumnBinding> &bindings,
								   std::set<std::pair<size_t, size_t>> &seen);

std::string
ExpressionSemanticKey(yaap::Expression *expression)
{
	if (!expression)
		return "<null>";

	std::stringstream ss;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
			ss << "col:" << column->table_name << "." << column->column_name;
			break;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			auto *constant = static_cast<yaap::BoundConstantExpression *>(expression);
			ss << "const:" << (constant->IsNull() ? "NULL" : constant->Text());
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *function = static_cast<yaap::BoundFunctionExpression *>(expression);
			ss << "fn:" << function->function_name << "(";
			for (size_t i = 0; i < function->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(function->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *aggregate = static_cast<yaap::BoundAggregateExpression *>(expression);
			ss << "agg:" << aggregate->function_name
			   << (aggregate->is_distinct ? ":distinct(" : ":all(");
			for (size_t i = 0; i < aggregate->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(aggregate->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			auto *conjunction = static_cast<yaap::BoundConjunctionExpression *>(expression);
			ss << "conj:" << static_cast<int>(conjunction->conjunction_kind) << "(";
			for (size_t i = 0; i < conjunction->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(conjunction->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression);
			ss << "subquery:" << subquery->sublink_name << "(";
			for (size_t i = 0; i < subquery->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(subquery->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression);
			ss << "case(";
			for (size_t i = 0; i < c->case_checks.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << "when(" << ExpressionSemanticKey(c->case_checks[i].when_expr.get())
				   << "," << ExpressionSemanticKey(c->case_checks[i].then_expr.get()) << ")";
			}
			if (c->else_expr)
				ss << ",else(" << ExpressionSemanticKey(c->else_expr.get()) << ")";
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression);
			ss << "cast:" << cast->return_type.ToString() << "("
			   << ExpressionSemanticKey(cast->child.get()) << ")";
			break;
		}
		default:
			ss << "opaque";
			break;
	}
	return ss.str();
}

std::string
DerivedColumnName(yaap::Expression *expression, size_t index)
{
	if (!expression)
		return "col" + std::to_string(index + 1);
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
			return static_cast<yaap::BoundColumnRefExpression *>(expression)->column_name;
		case yaap::ExpressionType::BOUND_AGGREGATE:
			return static_cast<yaap::BoundAggregateExpression *>(expression)->function_name;
		case yaap::ExpressionType::BOUND_CONSTANT:
			return "const";
		default:
			return "col" + std::to_string(index + 1);
	}
}

std::string
DerivedTableName(yaap::Expression *expression, const std::string &fallback)
{
	if (expression != nullptr && expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		return static_cast<yaap::BoundColumnRefExpression *>(expression)->table_name;
	return fallback;
}

ProducedOutput
MakeProducedOutput(yaap::ColumnBinding binding,
				   std::string table_name,
				   std::string name,
				   LogicalType lt = LogicalType::Invalid(),
				   yaap::Expression *source_expression = nullptr)
{
	ProducedOutput output;
	output.binding = binding;
	output.name = std::move(name);
	output.semantic_key = source_expression != nullptr ? ExpressionSemanticKey(source_expression) : std::string();
	output.table_name = std::move(table_name);
	output.logical_type = lt;
	if (source_expression != nullptr)
	{
		if (!output.logical_type.IsValid())
			output.logical_type = source_expression->return_type;
		if (source_expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(source_expression);
			output.has_source_binding = true;
			output.source_binding = column->binding;
			output.not_null = column->not_null;
		}
	}
	return output;
}

bool
SameBinding(yaap::ColumnBinding left, yaap::ColumnBinding right)
{
	return left.table_index.index == right.table_index.index &&
		   left.column_index.index == right.column_index.index;
}

yaap::LogicalOperator *SkipTransparentOperators(yaap::LogicalOperator *input);

bool
CollectAggrefNodesWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	if (IsA(node, Aggref))
	{
		auto &aggrefs = *static_cast<std::vector<Aggref *> *>(context);
		auto *aggref = reinterpret_cast<Aggref *>(node);
		if (std::find(aggrefs.begin(), aggrefs.end(), aggref) == aggrefs.end())
			aggrefs.push_back(aggref);
		return false;
	}
	if (IsA(node, SubLink))
		return false;
	return expression_tree_walker(node, CollectAggrefNodesWalker, context);
}

std::vector<Aggref *>
CollectQueryAggregates(::Query *pg_query)
{
	std::vector<Aggref *> aggrefs;
	if (pg_query == nullptr)
		return aggrefs;

	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (te == nullptr || te->resjunk)
			continue;
		CollectAggrefNodesWalker(reinterpret_cast<Node *>(te->expr), &aggrefs);
	}
	if (pg_query->havingQual != nullptr)
		CollectAggrefNodesWalker(pg_query->havingQual, &aggrefs);
	if (pg_query->sortClause != nullptr)
	{
		foreach(lc, pg_query->sortClause)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle != nullptr && tle->resjunk)
				CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
		}
	}
	if (pg_query->windowClause != nullptr)
	{
		foreach(lc, pg_query->windowClause)
		{
			auto *wc = reinterpret_cast<WindowClause *>(lfirst(lc));
			if (wc == nullptr)
				continue;
			ListCell *wlc = nullptr;
			foreach(wlc, wc->partitionClause)
			{
				auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
				auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (tle != nullptr && tle->resjunk)
					CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
			}
			foreach(wlc, wc->orderClause)
			{
				auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
				auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (tle != nullptr && tle->resjunk)
					CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
			}
		}
	}
	return aggrefs;
}

bool
CollectGroupingFuncNodesWalker(::Node *node, void *context)
{
	if (node == nullptr)
		return false;
	auto &gfuncs = *static_cast<std::vector<GroupingFunc *> *>(context);
	if (IsA(node, GroupingFunc))
	{
		auto *gf = reinterpret_cast<GroupingFunc *>(node);
		if (gf->agglevelsup == 0)
			gfuncs.push_back(gf);
		return false;
	}
	if (IsA(node, SubLink))
		return false;
	return expression_tree_walker(node, CollectGroupingFuncNodesWalker, context);
}

std::vector<GroupingFunc *>
CollectQueryGroupingFuncs(::Query *pg_query)
{
	std::vector<GroupingFunc *> gfuncs;
	if (pg_query == nullptr)
		return gfuncs;
	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (te != nullptr && te->expr != nullptr)
			CollectGroupingFuncNodesWalker(reinterpret_cast<Node *>(te->expr), &gfuncs);
	}
	if (pg_query->havingQual != nullptr)
		CollectGroupingFuncNodesWalker(pg_query->havingQual, &gfuncs);
	return gfuncs;
}

yaap::LogicalOperator *
SkipTransparentOperators(yaap::LogicalOperator *input)
{
	while (input && (
			   (input->type == yaap::LogicalOperatorType::LOGICAL_FILTER && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_ORDER && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_LIMIT && input->children.size() == 1)))
	{
		input = input->children[0].get();
	}
	return input;
}

bool
TryResolveTargetListBinding(::Query *pg_query,
							TargetEntry *target_entry,
							yaap::LogicalOperator *input,
							std::unique_ptr<yaap::Expression> &out_expression)
{
	if (pg_query == nullptr || target_entry == nullptr || input == nullptr)
		return false;

	auto *producer = SkipTransparentOperators(input);
	if (producer == nullptr || producer->type != yaap::LogicalOperatorType::LOGICAL_PROJECTION)
		return false;

	auto *projection = static_cast<yaap::LogicalProjection *>(producer);
	size_t projected_idx = 0;
	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *candidate = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (candidate == nullptr || candidate->resjunk)
			continue;
		if (candidate == target_entry)
		{
			if (projected_idx >= projection->output_names.size() ||
				projected_idx >= projection->expressions.size())
				return false;
			out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{projected_idx}},
				"proj",
				projection->output_names[projected_idx],
				projection->expressions[projected_idx]->return_type);
			return true;
		}
		++projected_idx;
	}
	if (target_entry->resjunk && pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr)
	{
		std::vector<TargetEntry *> seen_junk;
		foreach(lc, pg_query->sortClause)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle == nullptr || !tle->resjunk)
				continue;
			bool dup = false;
			for (TargetEntry *prev : seen_junk)
			{
				if (prev == tle) { dup = true; break; }
			}
			if (dup)
				continue;
			const size_t idx = projected_idx + seen_junk.size();
			seen_junk.push_back(tle);
			if (tle == target_entry &&
				idx < projection->output_names.size() &&
				idx < projection->expressions.size())
			{
				out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
					"proj",
					projection->output_names[idx],
					projection->expressions[idx]->return_type);
				return true;
			}
		}
	}
	return false;
}

std::vector<ProducedOutput>
CollectProducedOutputs(yaap::LogicalOperator *input)
{
	std::vector<ProducedOutput> outputs;
	input = SkipTransparentOperators(input);
	if (!input)
		return outputs;

	switch (input->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
		{
			auto *projection = static_cast<yaap::LogicalProjection *>(input);
			for (size_t idx = 0; idx < projection->expressions.size(); ++idx)
			{
				auto *source = projection->expressions[idx].get();
				std::string name = idx < projection->output_names.size()
					? projection->output_names[idx]
					: "col" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "proj"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *aggregate = static_cast<yaap::LogicalAggregate *>(input);
			for (size_t idx = 0; idx < aggregate->groups.size(); ++idx)
			{
				auto *source = aggregate->groups[idx].get();
				std::string name = idx < aggregate->group_names.size()
					? aggregate->group_names[idx]
					: "group" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{aggregate->group_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "group"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx)
			{
				auto *source = aggregate->expressions[idx].get();
				std::string name = idx < aggregate->aggregate_names.size()
					? aggregate->aggregate_names[idx]
					: "agg" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{aggregate->aggregate_index, yaap::ProjectionIndex{idx}},
					"agg",
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(input);
			std::vector<ProducedOutput> left_outs;
			std::vector<ProducedOutput> right_outs;
			if (!setop->children.empty() && setop->children[0] != nullptr)
				left_outs = CollectProducedOutputs(setop->children[0].get());
			if (setop->children.size() > 1 && setop->children[1] != nullptr)
				right_outs = CollectProducedOutputs(setop->children[1].get());
			for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
			{
				LogicalType lt = (idx < left_outs.size()) ? left_outs[idx].logical_type : LogicalType::Invalid();
				if (idx < right_outs.size() &&
					lt.id == yaap::core::LogicalTypeId::DECIMAL &&
					right_outs[idx].logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
				{
					const int8_t ms = std::max(lt.scale, right_outs[idx].logical_type.scale);
					const uint8_t mp = std::max(lt.precision, right_outs[idx].logical_type.precision);
					const uint8_t op = (ms > 6 || mp > 18) ? 38 : 18;
					lt = LogicalType::Decimal(op, ms);
				}
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
					"setop",
					setop->output_names[idx],
					lt);
				if (idx < setop->output_semantic_keys.size() && !setop->output_semantic_keys[idx].empty())
					out.semantic_key = setop->output_semantic_keys[idx];
				outputs.push_back(std::move(out));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			auto *window = static_cast<yaap::LogicalWindow *>(input);
			if (window->children.size() == 1 && window->children[0] != nullptr)
			{
				auto child_outputs = CollectProducedOutputs(window->children[0].get());
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			for (size_t idx = 0; idx < window->function_names.size(); ++idx)
			{
				const LogicalType lt = idx < window->window_exprs.size()
					? window->window_exprs[idx].return_type
					: LogicalType::Invalid();
				std::string name = idx < window->output_names.size()
					? window->output_names[idx]
					: "window" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{window->table_index, yaap::ProjectionIndex{idx}},
					"window",
					std::move(name),
					lt));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
		{
			auto *delim_get = static_cast<yaap::LogicalDelimGet *>(input);
			for (size_t idx = 0; idx < delim_get->correlated_columns.size(); ++idx)
			{
				std::string name = idx < delim_get->output_names.size()
					? delim_get->output_names[idx]
					: "delim" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{delim_get->table_index, yaap::ProjectionIndex{idx}},
					"delim",
					std::move(name)));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		{
			if (input->children.size() == 2)
				return CollectProducedOutputs(input->children[1].get());
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
		{
			auto *cte_ref = static_cast<yaap::LogicalCTERef *>(input);
			for (size_t idx = 0; idx < cte_ref->output_names.size(); ++idx)
			{
				const LogicalType lt = idx < cte_ref->output_types.size()
					? cte_ref->output_types[idx].logical_type
					: LogicalType::Invalid();
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{cte_ref->table_index, yaap::ProjectionIndex{idx}},
					cte_ref->cte_name.empty() ? "cte" : cte_ref->cte_name,
					cte_ref->output_names[idx],
					lt));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
		{
			auto *join = dynamic_cast<yaap::LogicalComparisonJoin *>(input);
			const bool left_only_output = (join != nullptr) &&
				(join->join_type == yaap::JOIN_MARK ||
				 join->join_type == yaap::JOIN_SEMI ||
				 join->join_type == yaap::JOIN_ANTI);
			for (size_t child_idx = 0; child_idx < input->children.size(); ++child_idx)
			{
				if (left_only_output && child_idx > 0)
					continue;
				auto child_outputs = CollectProducedOutputs(input->children[child_idx].get());
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			if (join != nullptr && join->has_mark_index)
			{
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{join->mark_index, yaap::ProjectionIndex{0}},
					"subquery",
					"mark",
					LogicalType::Boolean()));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_GET:
		{
			auto *get = static_cast<yaap::LogicalGet *>(input);
			for (size_t idx = 0; idx < get->output_names.size(); ++idx)
			{
				const LogicalType lt = idx < get->output_types.size()
					? get->output_types[idx].logical_type
					: LogicalType::Invalid();
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{get->table_index, yaap::ProjectionIndex{idx}},
					get->table_name,
					get->output_names[idx],
					lt));
			}
			break;
		}
		default:
			break;
	}
	return outputs;
}

std::vector<ProducedOutput>
ProducedOutputsFromPlanHead(yaap::LogicalOperator *plan)
{
	yaap::LogicalOperator *eff = SkipTransparentOperators(plan);
	while (eff && eff->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
		   eff->children.size() == 2 && eff->children[1] != nullptr)
		eff = SkipTransparentOperators(eff->children[1].get());
	return CollectProducedOutputs(eff);
}

void
CollectColumnBindingsInternal(yaap::Expression *expression,
							  const std::set<size_t> &allowed_tables,
							  std::vector<yaap::ColumnBinding> &bindings,
							  std::set<std::pair<size_t, size_t>> &seen)
{
	if (!expression)
		return;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
			if (allowed_tables.empty() ||
				allowed_tables.find(column->binding.table_index.index) != allowed_tables.end())
			{
				auto key = std::make_pair(column->binding.table_index.index,
										  column->binding.column_index.index);
				if (seen.insert(key).second)
					bindings.push_back(column->binding);
			}
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (auto &ch : static_cast<yaap::BoundFunctionExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_AGGREGATE:
			for (auto &ch : static_cast<yaap::BoundAggregateExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression);
			for (auto &chk : c->case_checks)
			{
				CollectColumnBindingsInternal(chk.when_expr.get(), allowed_tables, bindings, seen);
				CollectColumnBindingsInternal(chk.then_expr.get(), allowed_tables, bindings, seen);
			}
			CollectColumnBindingsInternal(c->else_expr.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
			CollectColumnBindingsInternal(
				static_cast<yaap::BoundCastExpression *>(expression)->child.get(),
				allowed_tables, bindings, seen);
			break;
		default:
			break;
	}
}

std::vector<yaap::ColumnBinding>
CollectColumnBindings(yaap::Expression *expression, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> bindings;
	std::set<std::pair<size_t, size_t>> seen;
	CollectColumnBindingsInternal(expression, allowed_tables, bindings, seen);
	return bindings;
}

void
CollectCorrelatedColumnsFromPlan(yaap::LogicalOperator *op,
								 const std::set<size_t> &allowed_tables,
								 std::vector<yaap::ColumnBinding> &bindings,
								 std::set<std::pair<size_t, size_t>> &seen)
{
	if (!op)
		return;
	auto collect_list = [&](std::vector<std::unique_ptr<yaap::Expression>> &exprs) {
		for (auto &e : exprs)
		{
			for (const auto &b : CollectColumnBindings(e.get(), allowed_tables))
			{
				if (seen.insert({b.table_index.index, b.column_index.index}).second)
					bindings.push_back(b);
			}
		}
	};
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
			collect_list(static_cast<yaap::LogicalFilter *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			collect_list(static_cast<yaap::LogicalProjection *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(op);
			collect_list(agg->groups);
			collect_list(agg->expressions);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DISTINCT:
			collect_list(static_cast<yaap::LogicalDistinct *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_ORDER:
			for (auto &o : static_cast<yaap::LogicalOrder *>(op)->orders)
				CollectColumnBindingsInternal(o.expression.get(), allowed_tables, bindings, seen);
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			auto *w = static_cast<yaap::LogicalWindow *>(op);
			collect_list(w->partitions);
			for (auto &o : w->orders)
				CollectColumnBindingsInternal(o.expression.get(), allowed_tables, bindings, seen);
			for (auto &we : w->window_exprs)
				collect_list(we.args);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_LIMIT:
		{
			auto *lim = static_cast<yaap::LogicalLimit *>(op);
			CollectColumnBindingsInternal(lim->limit_count.get(), allowed_tables, bindings, seen);
			CollectColumnBindingsInternal(lim->limit_offset.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
			collect_list(static_cast<yaap::LogicalComparisonJoin *>(op)->conditions);
			break;
		default:
			break;
	}
	for (auto &ch : op->children)
		CollectCorrelatedColumnsFromPlan(ch.get(), allowed_tables, bindings, seen);
}

std::vector<yaap::ColumnBinding>
CollectCorrelatedColumnsFromPlan(yaap::LogicalOperator *op, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> bindings;
	std::set<std::pair<size_t, size_t>> seen;
	CollectCorrelatedColumnsFromPlan(op, allowed_tables, bindings, seen);
	return bindings;
}

void
CollectOutputTables(yaap::LogicalOperator *op, std::set<size_t> &table_indexes)
{
	if (!op)
		return;
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
			table_indexes.insert(static_cast<yaap::LogicalGet *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			table_indexes.insert(static_cast<yaap::LogicalProjection *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(op);
			table_indexes.insert(agg->group_index.index);
			table_indexes.insert(agg->aggregate_index.index);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
			table_indexes.insert(static_cast<yaap::LogicalSetOperation *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
			table_indexes.insert(static_cast<yaap::LogicalWindow *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
			table_indexes.insert(static_cast<yaap::LogicalDelimGet *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
				CollectOutputTables(op->children[1].get(), table_indexes);
			return;
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
			table_indexes.insert(static_cast<yaap::LogicalCTERef *>(op)->table_index.index);
			return;
		default:
			break;
	}
	for (auto &ch : op->children)
		CollectOutputTables(ch.get(), table_indexes);
}

std::string
SubLinkName(int sublink_type)
{
	switch (sublink_type)
	{
		case 0: return "EXISTS";
		case 1: return "ALL";
		case 2: return "ANY";
		case 3: return "ROWCOMPARE";
		case 4: return "EXPR";
		case 5: return "MULTIEXPR";
		case 6: return "ARRAY";
		case 7: return "CTE";
		default: return "SUBLINK";
	}
}

WindowClause *
FindWindowClause(::Query *pg_query, Index winref)
{
	if (!pg_query)
		return nullptr;
	ListCell *lc;
	foreach(lc, pg_query->windowClause)
	{
		auto *wc = static_cast<WindowClause *>(lfirst(lc));
		if (wc->winref == winref)
			return wc;
	}
	return nullptr;
}

bool
IsNotConjunction(yaap::Expression *expression)
{
	if (!expression || expression->type != yaap::ExpressionType::BOUND_CONJUNCTION)
		return false;
	auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
	return conj->conjunction_kind == yaap::ConjunctionKind::NOT && conj->children.size() == 1;
}

yaap::BoundSubqueryExpression *
ExtractTopLevelSubquery(yaap::Expression *expression)
{
	if (!expression)
		return nullptr;
	if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
		return static_cast<yaap::BoundSubqueryExpression *>(expression);
	if (IsNotConjunction(expression))
	{
		auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
		if (conj->children[0] &&
			conj->children[0]->type == yaap::ExpressionType::BOUND_SUBQUERY)
			return static_cast<yaap::BoundSubqueryExpression *>(conj->children[0].get());
	}
	return nullptr;
}

std::unique_ptr<yaap::Expression>
RewriteSubqueryParams(std::unique_ptr<yaap::Expression> expression,
					  const std::vector<ProducedOutput> &outputs,
					  size_t &output_index)
{
	if (!expression)
		return nullptr;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (auto &ch : static_cast<yaap::BoundFunctionExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_AGGREGATE:
			for (auto &ch : static_cast<yaap::BoundAggregateExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				chk.when_expr = RewriteSubqueryParams(std::move(chk.when_expr), outputs, output_index);
				chk.then_expr = RewriteSubqueryParams(std::move(chk.then_expr), outputs, output_index);
			}
			if (c->else_expr)
				c->else_expr = RewriteSubqueryParams(std::move(c->else_expr), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
			cast->child = RewriteSubqueryParams(std::move(cast->child), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			auto *c = static_cast<yaap::BoundConstantExpression *>(expression.get());
			if (!c->IsNull() && c->Text().rfind("param$", 0) == 0 && output_index < outputs.size())
			{
				const auto &output = outputs[output_index++];
				const LogicalType rt = output.logical_type.IsValid()
					? output.logical_type
					: c->return_type;
				return std::make_unique<yaap::BoundColumnRefExpression>(
					output.binding, "subquery", output.name, rt);
			}
			return expression;
		}
		default:
			return expression;
	}
}

std::unique_ptr<yaap::LogicalOperator>
BuildDependentJoin(QueryBinder &binder,
				   std::unique_ptr<yaap::LogicalOperator> left,
				   yaap::BoundSubqueryExpression *subquery,
				   bool negated)
{
	if (!subquery || !subquery->subquery_plan)
		throw yaap::UnsupportedQueryException("Unsupported subquery predicate");

	std::unique_ptr<yaap::LogicalOperator> right = std::move(subquery->subquery_plan);
	int join_type = yaap::JOIN_SEMI;
	if (subquery->sublink_name == "EXISTS")
		join_type = yaap::JOIN_MARK;
	else if (subquery->sublink_name == "ANY")
		join_type = yaap::JOIN_MARK;
	else if (subquery->sublink_name == "ALL")
		join_type = negated ? yaap::JOIN_SEMI : yaap::JOIN_ANTI;
	else if (subquery->sublink_name == "ROWCOMPARE" ||
			 subquery->sublink_name == "EXPR" ||
			 subquery->sublink_name == "MULTIEXPR")
		join_type = yaap::JOIN_SINGLE;

	auto join = std::make_unique<yaap::LogicalDependentJoin>(join_type);
	join->dependent = true;
	join->invert_result = negated;
	join->null_aware_mark = false;
	if (join_type == yaap::JOIN_MARK)
	{
		join->mark_index = binder.GenerateTableIndex();
		join->has_mark_index = true;
	}
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));

	if (!subquery->children.empty())
	{
		auto outputs = CollectProducedOutputs(join->children[1].get());
		if (!outputs.empty())
		{
			size_t output_index = 0;
			auto condition = RewriteSubqueryParams(std::move(subquery->children[0]), outputs, output_index);
			if (condition)
				join->conditions.push_back(std::move(condition));
		}
	}

	if (subquery->sublink_name == "ANY" && negated)
	{
		bool has_equality = false;
		bool keys_proven_not_null = true;
		for (const auto &condition : join->conditions)
		{
			if (!condition || condition->type != yaap::ExpressionType::BOUND_FUNCTION)
				continue;
			auto *function = static_cast<yaap::BoundFunctionExpression *>(condition.get());
			if (function->function_name != "=" || function->children.size() != 2 ||
				function->children[0]->type != yaap::ExpressionType::BOUND_COLUMN_REF ||
				function->children[1]->type != yaap::ExpressionType::BOUND_COLUMN_REF)
				continue;
			has_equality = true;
			keys_proven_not_null = keys_proven_not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[0].get())->not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[1].get())->not_null;
		}
		join->null_aware_mark = !has_equality || !keys_proven_not_null;
	}

	if (!join->children.empty() && join->children[0] != nullptr)
		join->estimated_cardinality = join->children[0]->estimated_cardinality;

	std::set<size_t> left_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
	if (!join->correlated_columns.empty())
	{
		join->perform_delim = true;
		join->any_join = (join_type == yaap::JOIN_MARK);
	}
	else
	{
		join->dependent = false;
		join->perform_delim = false;
		join->any_join = false;
		join->type = yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
	}
	return join;
}

bool
PromoteScalarSubqueryExpression(std::unique_ptr<yaap::Expression> &expression,
								std::unique_ptr<yaap::LogicalOperator> &plan,
								QueryBinder &binder)
{
	if (!expression)
		return false;

	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			bool promoted = false;
			for (auto &c : static_cast<yaap::BoundFunctionExpression *>(expression.get())->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			bool promoted = false;
			for (auto &c : static_cast<yaap::BoundAggregateExpression *>(expression.get())->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			bool promoted = false;
			for (auto &c : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			bool promoted = false;
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				promoted = PromoteScalarSubqueryExpression(chk.when_expr, plan, binder) || promoted;
				promoted = PromoteScalarSubqueryExpression(chk.then_expr, plan, binder) || promoted;
			}
			if (c->else_expr)
				promoted = PromoteScalarSubqueryExpression(c->else_expr, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CAST:
			return PromoteScalarSubqueryExpression(
				static_cast<yaap::BoundCastExpression *>(expression.get())->child, plan, binder);
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
			if (!subquery->subquery_plan)
				return false;
			if (subquery->sublink_type == 0 || subquery->sublink_type == 2)
			{
				auto join_plan = BuildDependentJoin(binder, std::move(plan), subquery, false);
				auto *join = static_cast<yaap::LogicalComparisonJoin *>(join_plan.get());
				if (!join->has_mark_index)
					return false;
				expression = std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{join->mark_index, yaap::ProjectionIndex{0}},
					"subquery", "mark", LogicalType::Boolean());
				plan = std::move(join_plan);
				return true;
			}
			if (subquery->sublink_type != 3 && subquery->sublink_type != 4 && subquery->sublink_type != 5)
				return false;

			auto outputs = CollectProducedOutputs(subquery->subquery_plan.get());
			if (outputs.size() != 1)
				return false;

			auto subquery_plan = std::move(subquery->subquery_plan);
			auto output = outputs.front();
			const LogicalType col_lt = output.logical_type.IsValid()
				? output.logical_type
				: expression->return_type;
			expression = std::make_unique<yaap::BoundColumnRefExpression>(
				output.binding, "subquery", output.name, col_lt);

			if (!plan)
			{
				plan = std::move(subquery_plan);
				return true;
			}

			auto join = std::make_unique<yaap::LogicalDependentJoin>(yaap::JOIN_SINGLE);
			join->dependent = true;
			join->children.push_back(std::move(plan));
			join->children.push_back(std::move(subquery_plan));
			join->estimated_cardinality = join->children[0]->estimated_cardinality;
			std::set<size_t> left_tables;
			CollectOutputTables(join->children[0].get(), left_tables);
			join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
			if (!join->correlated_columns.empty())
			{
				join->perform_delim = true;
			}
			else
			{
				join->dependent = false;
				join->perform_delim = false;
				join->any_join = false;
				join->type = yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
			}
			plan = std::move(join);
			return true;
		}
		default:
			return false;
	}
}

inline LogicalType
MergeRewrittenColumnType(const LogicalType &produced_lt, const LogicalType &expr_lt) noexcept
{
	if (!produced_lt.IsValid())
		return expr_lt;
	if (expr_lt.IsValid() &&
		expr_lt.id == produced_lt.id &&
		expr_lt.physical_type == produced_lt.physical_type &&
		expr_lt.collation_tag != 0 &&
		expr_lt.collation_tag != produced_lt.collation_tag)
	{
		LogicalType out = produced_lt;
		out.collation_tag = expr_lt.collation_tag;
		out.capabilities = expr_lt.capabilities;
		out.flags = expr_lt.flags;
		return out;
	}
	return produced_lt;
}

std::unique_ptr<yaap::Expression>
TryRewriteToProducedOutput(yaap::LogicalOperator *input,
						   yaap::Expression *expression,
						   const std::string &fingerprint)
{
	if (input == nullptr || expression == nullptr)
		return nullptr;

	auto outputs = CollectProducedOutputs(input);
	auto find_unique = [&](auto predicate) -> const ProducedOutput * {
		const ProducedOutput *matched_output = nullptr;
		for (const auto &output : outputs)
		{
			if (!predicate(output))
				continue;
			if (matched_output != nullptr)
				return nullptr;
			matched_output = &output;
		}
		return matched_output;
	};

	const ProducedOutput *matched_output = nullptr;
	if (expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
	{
		auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
		matched_output = find_unique([&](const ProducedOutput &output) {
			return SameBinding(output.binding, column->binding);
		});
		if (matched_output == nullptr)
		{
			matched_output = find_unique([&](const ProducedOutput &output) {
				return output.has_source_binding && SameBinding(output.source_binding, column->binding);
			});
		}
	}
	if (matched_output == nullptr)
	{
		matched_output = find_unique([&](const ProducedOutput &output) {
			return !output.semantic_key.empty() && output.semantic_key == fingerprint;
		});
	}
	if (matched_output == nullptr)
		return nullptr;

	const LogicalType col_lt = MergeRewrittenColumnType(
		matched_output->logical_type, expression->return_type);
	auto result = std::make_unique<yaap::BoundColumnRefExpression>(
		matched_output->binding,
		matched_output->table_name.empty() ? "output" : matched_output->table_name,
		matched_output->name,
		col_lt);
	result->not_null = matched_output->not_null;
	return result;
}

std::unique_ptr<yaap::Expression>
RewriteToProducedBinding(yaap::LogicalOperator *input,
						 std::unique_ptr<yaap::Expression> expression)
{
	if (!input || !expression)
		return expression;

	yaap::LogicalOperator *eff_input = SkipTransparentOperators(input);
	while (eff_input && eff_input->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
		   eff_input->children.size() == 2 && eff_input->children[1] != nullptr)
		eff_input = SkipTransparentOperators(eff_input->children[1].get());

	{
		const std::string raw_fp = ExpressionSemanticKey(expression.get());
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(eff_input);
			for (size_t idx = 0; idx < setop->output_semantic_keys.size() && idx < setop->output_names.size(); ++idx)
			{
				if (!setop->output_semantic_keys[idx].empty() && setop->output_semantic_keys[idx] == raw_fp)
				{
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
						"setop", setop->output_names[idx], expression->return_type);
				}
			}
		}
		else if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(eff_input);
			for (size_t idx = 0; idx < agg->groups.size(); ++idx)
			{
				if (ExpressionSemanticKey(agg->groups[idx].get()) == raw_fp ||
					(idx < agg->raw_group_keys.size() && agg->raw_group_keys[idx] == raw_fp))
				{
					auto *src = agg->groups[idx].get();
					auto *src_ref = (src && src->type == yaap::ExpressionType::BOUND_COLUMN_REF)
						? static_cast<yaap::BoundColumnRefExpression *>(src) : nullptr;
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg->group_index, yaap::ProjectionIndex{idx}},
						src_ref ? src_ref->table_name : "group",
						idx < agg->group_names.size() ? agg->group_names[idx]
							: (src_ref ? src_ref->column_name : DerivedColumnName(src, idx)),
						lt);
				}
			}
			for (size_t idx = 0; idx < agg->expressions.size(); ++idx)
			{
				if (ExpressionSemanticKey(agg->expressions[idx].get()) == raw_fp ||
					(idx < agg->raw_aggregate_keys.size() && agg->raw_aggregate_keys[idx] == raw_fp))
				{
					auto *src = agg->expressions[idx].get();
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg->aggregate_index, yaap::ProjectionIndex{idx}},
						"agg",
						idx < agg->aggregate_names.size() ? agg->aggregate_names[idx]
							: DerivedColumnName(src, idx),
						lt);
				}
			}
		}
		else if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
		{
			auto *proj = static_cast<yaap::LogicalProjection *>(eff_input);
			for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
			{
				if (ExpressionSemanticKey(proj->expressions[idx].get()) == raw_fp)
				{
					auto *src = proj->expressions[idx].get();
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{proj->table_index, yaap::ProjectionIndex{idx}},
						"proj",
						idx < proj->output_names.size() ? proj->output_names[idx]
							: DerivedColumnName(src, idx),
						lt);
				}
			}
		}
	}

	if (expression->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		for (auto &c : static_cast<yaap::BoundFunctionExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_AGGREGATE)
	{
		for (auto &c : static_cast<yaap::BoundAggregateExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		for (auto &c : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
	{
		for (auto &c : static_cast<yaap::BoundSubqueryExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CASE)
	{
		auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
		for (auto &chk : c->case_checks)
		{
			chk.when_expr = RewriteToProducedBinding(input, std::move(chk.when_expr));
			chk.then_expr = RewriteToProducedBinding(input, std::move(chk.then_expr));
		}
		if (c->else_expr)
			c->else_expr = RewriteToProducedBinding(input, std::move(c->else_expr));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CAST)
	{
		auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
		cast->child = RewriteToProducedBinding(input, std::move(cast->child));
	}

	input = SkipTransparentOperators(input);
	std::string fingerprint = ExpressionSemanticKey(expression.get());

	if (input->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(input);
		for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
		{
			if (ExpressionSemanticKey(proj->expressions[idx].get()) == fingerprint)
			{
				auto *src = proj->expressions[idx].get();
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{proj->table_index, yaap::ProjectionIndex{idx}},
					"proj",
					idx < proj->output_names.size() ? proj->output_names[idx]
						: DerivedColumnName(src, idx),
					lt);
			}
		}
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<yaap::LogicalAggregate *>(input);
		for (size_t idx = 0; idx < agg->groups.size(); ++idx)
		{
			if (ExpressionSemanticKey(agg->groups[idx].get()) == fingerprint ||
				(idx < agg->raw_group_keys.size() && agg->raw_group_keys[idx] == fingerprint))
			{
				auto *src = agg->groups[idx].get();
				auto *src_ref = (src && src->type == yaap::ExpressionType::BOUND_COLUMN_REF)
					? static_cast<yaap::BoundColumnRefExpression *>(src) : nullptr;
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg->group_index, yaap::ProjectionIndex{idx}},
					src_ref ? src_ref->table_name : "group",
					idx < agg->group_names.size() ? agg->group_names[idx]
						: (src_ref ? src_ref->column_name : DerivedColumnName(src, idx)),
					lt);
			}
		}
		for (size_t idx = 0; idx < agg->expressions.size(); ++idx)
		{
			if (ExpressionSemanticKey(agg->expressions[idx].get()) == fingerprint ||
				(idx < agg->raw_aggregate_keys.size() && agg->raw_aggregate_keys[idx] == fingerprint))
			{
				auto *src = agg->expressions[idx].get();
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg->aggregate_index, yaap::ProjectionIndex{idx}},
					"agg",
					idx < agg->aggregate_names.size() ? agg->aggregate_names[idx]
						: DerivedColumnName(src, idx),
					lt);
			}
		}
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
	{
		auto *window = static_cast<yaap::LogicalWindow *>(input);
		if (expression->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			auto *function = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			for (size_t idx = 0; idx < window->function_names.size(); ++idx)
			{
				const bool winref_ok =
					(window->winref == 0 || function->winref == 0 || function->winref == window->winref);
				if (!winref_ok || window->function_names[idx] != function->function_name)
					continue;
				bool args_match = false;
				if (idx < window->window_exprs.size())
				{
					const auto &wexpr = window->window_exprs[idx];
					if (wexpr.args.size() == function->children.size())
					{
						args_match = true;
						for (size_t a = 0; a < wexpr.args.size(); ++a)
						{
							if (ExpressionSemanticKey(wexpr.args[a].get()) !=
								ExpressionSemanticKey(function->children[a].get()))
							{
								args_match = false;
								break;
							}
						}
					}
				}
				else
				{
					args_match = function->children.empty();
				}
				if (args_match)
				{
					const LogicalType lt = MergeRewrittenColumnType(
						idx < window->window_exprs.size()
							? window->window_exprs[idx].return_type
							: LogicalType::Invalid(),
						expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{window->table_index, yaap::ProjectionIndex{idx}},
						"window",
						idx < window->output_names.size()
							? window->output_names[idx] : "window" + std::to_string(idx + 1),
						lt);
				}
			}
		}
		if (window->children.size() == 1 && window->children[0] != nullptr)
			return RewriteToProducedBinding(window->children[0].get(), std::move(expression));
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
		input->children.size() == 2 && input->children[1] != nullptr)
		return RewriteToProducedBinding(input->children[1].get(), std::move(expression));

	if (input->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT &&
		input->children.size() == 1 && input->children[0] != nullptr)
		return RewriteToProducedBinding(input->children[0].get(), std::move(expression));

	auto is_setop_chain = [](yaap::LogicalOperator *node) -> bool {
		auto *eff = SkipTransparentOperators(node);
		if (eff == nullptr)
			return false;
		if (eff->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
			return true;
		if (eff->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
		{
			auto *j = static_cast<yaap::LogicalComparisonJoin *>(eff);
			return j->join_type == yaap::JOIN_SEMI || j->join_type == yaap::JOIN_ANTI;
		}
		return false;
	};

	if (input->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		input->children.size() == 2 && input->children[0] != nullptr)
	{
		auto *join = static_cast<yaap::LogicalComparisonJoin *>(input);
		if ((join->join_type == yaap::JOIN_SEMI || join->join_type == yaap::JOIN_ANTI) &&
			is_setop_chain(input->children[0].get()))
			return RewriteToProducedBinding(input->children[0].get(), std::move(expression));
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
	{
		auto *setop = static_cast<yaap::LogicalSetOperation *>(input);
		if (input->children.size() == 2)
		{
			if (is_setop_chain(input->children[0].get()))
			{
				expression = RewriteToProducedBinding(input->children[0].get(), std::move(expression));
				fingerprint = ExpressionSemanticKey(expression.get());
			}
			if (is_setop_chain(input->children[1].get()))
			{
				expression = RewriteToProducedBinding(input->children[1].get(), std::move(expression));
				fingerprint = ExpressionSemanticKey(expression.get());
			}
			auto left_outputs = CollectProducedOutputs(input->children[0].get());
			auto right_outputs = CollectProducedOutputs(input->children[1].get());
			if (expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
			{
				auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression.get());
				for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
				{
					const bool ml = idx < left_outputs.size() &&
						SameBinding(left_outputs[idx].binding, column->binding);
					const bool mr = idx < right_outputs.size() &&
						SameBinding(right_outputs[idx].binding, column->binding);
					if (ml || mr)
					{
						const LogicalType lt = MergeRewrittenColumnType(
							idx < left_outputs.size()
								? left_outputs[idx].logical_type
								: LogicalType::Invalid(),
							expression->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
							"setop", setop->output_names[idx], lt);
					}
				}
			}
			for (size_t idx = 0; idx < left_outputs.size() && idx < setop->output_names.size(); ++idx)
			{
				yaap::BoundColumnRefExpression lprobe(
					left_outputs[idx].binding, "setop_child", left_outputs[idx].name);
				if (ExpressionSemanticKey(&lprobe) == fingerprint)
				{
					const LogicalType lt = MergeRewrittenColumnType(
						left_outputs[idx].logical_type, expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
						"setop", setop->output_names[idx], lt);
				}
				if (idx < right_outputs.size())
				{
					yaap::BoundColumnRefExpression rprobe(
						right_outputs[idx].binding, "setop_child", right_outputs[idx].name);
					if (ExpressionSemanticKey(&rprobe) == fingerprint)
					{
						const LogicalType lt = MergeRewrittenColumnType(
							left_outputs[idx].logical_type, expression->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
							"setop", setop->output_names[idx], lt);
					}
				}
			}
		}
	}

	if (auto produced = TryRewriteToProducedOutput(input, expression.get(), fingerprint))
		return produced;

	return expression;
}

std::vector<std::set<Index>>
ExpandGroupingSetNode(GroupingSet *gs)
{
	if (gs == nullptr)
		return {{}};
	switch (gs->kind)
	{
		case GROUPING_SET_EMPTY:
			return {{}};
		case GROUPING_SET_SIMPLE:
		{
			std::set<Index> refs;
			ListCell *lc;
			foreach(lc, gs->content)
				refs.insert(static_cast<Index>(lfirst_int(lc)));
			return {std::move(refs)};
		}
		case GROUPING_SET_ROLLUP:
		{
			std::vector<std::vector<std::set<Index>>> parts;
			ListCell *lc;
			foreach(lc, gs->content)
				parts.push_back(ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc))));
			std::vector<std::set<Index>> out;
			for (size_t prefix_len = parts.size(); ; --prefix_len)
			{
				std::vector<std::set<Index>> cur = {{}};
				for (size_t i = 0; i < prefix_len; ++i)
				{
					std::vector<std::set<Index>> next;
					for (const auto &lhs : cur)
					{
						for (const auto &rhs : parts[i])
						{
							std::set<Index> merged = lhs;
							merged.insert(rhs.begin(), rhs.end());
							next.push_back(std::move(merged));
						}
					}
					cur = std::move(next);
				}
				for (auto &s : cur)
					out.push_back(std::move(s));
				if (prefix_len == 0)
					break;
			}
			return out;
		}
		case GROUPING_SET_CUBE:
		{
			std::vector<std::vector<std::set<Index>>> parts;
			ListCell *lc;
			foreach(lc, gs->content)
				parts.push_back(ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc))));
			if (parts.size() > 16)
				throw yaap::UnsupportedQueryException("CUBE with more than 16 elements is not supported");
			std::vector<std::set<Index>> out;
			const size_t total = size_t{1} << parts.size();
			for (size_t mask = total; mask-- > 0;)
			{
				std::vector<std::set<Index>> cur = {{}};
				for (size_t i = 0; i < parts.size(); ++i)
				{
					if (((mask >> i) & 1u) == 0)
						continue;
					std::vector<std::set<Index>> next;
					for (const auto &lhs : cur)
					{
						for (const auto &rhs : parts[i])
						{
							std::set<Index> merged = lhs;
							merged.insert(rhs.begin(), rhs.end());
							next.push_back(std::move(merged));
						}
					}
					cur = std::move(next);
				}
				for (auto &s : cur)
					out.push_back(std::move(s));
			}
			return out;
		}
		case GROUPING_SET_SETS:
		{
			std::vector<std::set<Index>> out;
			ListCell *lc;
			foreach(lc, gs->content)
			{
				auto sub = ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc)));
				for (auto &s : sub)
					out.push_back(std::move(s));
			}
			return out;
		}
		default:
			throw yaap::UnsupportedQueryException("Unsupported GroupingSet kind");
	}
}

std::vector<std::set<Index>>
ExpandQueryGroupingSets(::Query *pg_query)
{
	if (pg_query == nullptr || pg_query->groupingSets == nullptr)
		return {};
	std::vector<std::set<Index>> cur = {{}};
	ListCell *lc;
	foreach(lc, pg_query->groupingSets)
	{
		auto part = ExpandGroupingSetNode(static_cast<GroupingSet *>(lfirst(lc)));
		std::vector<std::set<Index>> next;
		for (const auto &lhs : cur)
		{
			for (const auto &rhs : part)
			{
				std::set<Index> merged = lhs;
				merged.insert(rhs.begin(), rhs.end());
				next.push_back(std::move(merged));
			}
		}
		cur = std::move(next);
	}
	return cur;
}

void
CollectExprColRefs(const yaap::Expression *expr,
				   std::vector<const yaap::BoundColumnRefExpression *> &out,
				   std::set<std::pair<size_t, size_t>> &seen)
{
	if (!expr)
		return;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *col = static_cast<const yaap::BoundColumnRefExpression *>(expr);
			if (seen.insert({col->binding.table_index.index, col->binding.column_index.index}).second)
				out.push_back(col);
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundFunctionExpression *>(expr)->children)
				CollectExprColRefs(ch.get(), out, seen);
			break;
		case yaap::ExpressionType::BOUND_AGGREGATE:
			for (const auto &ch : static_cast<const yaap::BoundAggregateExpression *>(expr)->children)
				CollectExprColRefs(ch.get(), out, seen);
			break;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				CollectExprColRefs(ch.get(), out, seen);
			break;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				CollectExprColRefs(chk.when_expr.get(), out, seen);
				CollectExprColRefs(chk.then_expr.get(), out, seen);
			}
			CollectExprColRefs(c->else_expr.get(), out, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
			CollectExprColRefs(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get(), out, seen);
			break;
		default:
			break;
	}
}

std::unique_ptr<yaap::Expression>
CloneExprWithBindingMap(const yaap::Expression *expr,
						const std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> &bmap)
{
	if (!expr)
		return nullptr;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *col = static_cast<const yaap::BoundColumnRefExpression *>(expr);
			auto it = bmap.find({col->binding.table_index.index, col->binding.column_index.index});
			yaap::ColumnBinding new_b = (it != bmap.end()) ? it->second : col->binding;
			auto copy = std::make_unique<yaap::BoundColumnRefExpression>(
				new_b, col->table_name, col->column_name, col->return_type);
			copy->not_null = col->not_null;
			return copy;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
			return static_cast<const yaap::BoundConstantExpression *>(expr)->Clone();
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			auto copy = fn->CloneHeader();
			for (const auto &ch : fn->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			return copy;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			auto copy = agg->CloneHeader();
			for (const auto &ch : agg->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			return copy;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			auto *conj = static_cast<const yaap::BoundConjunctionExpression *>(expr);
			auto copy = std::make_unique<yaap::BoundConjunctionExpression>(conj->conjunction_kind);
			copy->return_type = conj->return_type;
			for (const auto &ch : conj->children)
				copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
			return copy;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			auto copy = std::make_unique<yaap::BoundCaseExpression>(c->return_type);
			copy->case_checks.reserve(c->case_checks.size());
			for (const auto &chk : c->case_checks)
			{
				yaap::CaseCheck cc;
				cc.when_expr = CloneExprWithBindingMap(chk.when_expr.get(), bmap);
				cc.then_expr = CloneExprWithBindingMap(chk.then_expr.get(), bmap);
				copy->case_checks.push_back(std::move(cc));
			}
			copy->else_expr = CloneExprWithBindingMap(c->else_expr.get(), bmap);
			return copy;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
			return std::make_unique<yaap::BoundCastExpression>(
				CloneExprWithBindingMap(cast->child.get(), bmap),
				cast->return_type,
				cast->bound_fn,
				cast->try_cast);
		}
		default:
			throw yaap::UnsupportedQueryException("Unsupported expression inside GROUPING SETS / ROLLUP");
	}
}

/*
 * Context for collecting the window functions of a target-list entry.
 *
 * `at_top` is still true while the walk has only passed through relabels, i.e.
 * while the window function is the whole entry: only then does the entry's name
 * become the window output's name.
 */
struct YaapWindowFuncCollectContext
{
	std::vector<std::pair<::WindowFunc *, std::string>> *out;
	std::string name;
	bool		at_top = true;
};

/*
 * Walks every expression node with expression_tree_walker, so a window function
 * is found however deeply it is wrapped.  The previous hand-written walker only
 * descended through operators, functions, CASE, COALESCE, boolean tests,
 * relabels, null tests and NULLIF: under anything else (an I/O conversion cast
 * such as lag(x)::text, GREATEST/LEAST, an array constructor, a domain
 * coercion, ...) the window function was never registered, no window operator
 * was built, and its placeholder -- a plain copy of the first argument -- was
 * evaluated instead: lag(id) OVER (...)::text returned id, rank() OVER (...)::text
 * returned the first column of the row.
 */
static bool
pg_yaap_collect_window_funcs_walker(::Node *node, void *cptr)
{
	auto *ctx = static_cast<YaapWindowFuncCollectContext *>(cptr);

	if (node == nullptr)
		return false;
	if (IsA(node, WindowFunc))
	{
		ctx->out->emplace_back(reinterpret_cast<::WindowFunc *>(node),
							   ctx->at_top ? ctx->name : std::string{});
		return false;
	}
	const bool saved_at_top = ctx->at_top;
	ctx->at_top = saved_at_top && IsA(node, RelabelType);
	const bool stop = expression_tree_walker(node, pg_yaap_collect_window_funcs_walker, cptr);
	ctx->at_top = saved_at_top;
	return stop;
}

void
CollectWindowFuncsInNode(::Node *node,
						 const std::string &top_name,
						 std::vector<std::pair<::WindowFunc *, std::string>> &out)
{
	if (!node)
		return;
	YaapWindowFuncCollectContext ctx;
	ctx.out = &out;
	ctx.name = top_name;
	ctx.at_top = true;
	(void) pg_yaap_collect_window_funcs_walker(node, &ctx);
}

bool
ExtractFrameOffsetConst(::Node *offset_node, int64_t &out_val)
{
	if (!offset_node)
		return false;
	for (;;)
	{
		if (IsA(offset_node, RelabelType))
		{
			offset_node = reinterpret_cast<::Node *>(reinterpret_cast<RelabelType *>(offset_node)->arg);
			continue;
		}
		if (IsA(offset_node, CoerceViaIO))
		{
			offset_node = reinterpret_cast<::Node *>(reinterpret_cast<CoerceViaIO *>(offset_node)->arg);
			continue;
		}
		if (IsA(offset_node, FuncExpr))
		{
			auto *fe = reinterpret_cast<FuncExpr *>(offset_node);
			if (list_length(fe->args) == 1 &&
				(fe->funcresulttype == INT2OID || fe->funcresulttype == INT4OID || fe->funcresulttype == INT8OID))
			{
				offset_node = static_cast<::Node *>(linitial(fe->args));
				continue;
			}
		}
		break;
	}
	if (!IsA(offset_node, Const))
		return false;
	auto *c = reinterpret_cast<Const *>(offset_node);
	if (c->constisnull)
		return false;
	switch (c->consttype)
	{
		case INT2OID: out_val = DatumGetInt16(c->constvalue); return true;
		case INT4OID: out_val = DatumGetInt32(c->constvalue); return true;
		case INT8OID: out_val = DatumGetInt64(c->constvalue); return true;
		default:      return false;
	}
}

LogicalType
ComputeWindowReturnType(yaap::WindowFunctionKind kind,
						const LogicalType &pg_bound_ret,
						const std::vector<std::unique_ptr<yaap::Expression>> &args)
{
	switch (kind)
	{
		case yaap::WindowFunctionKind::ROW_NUMBER:
		case yaap::WindowFunctionKind::RANK:
		case yaap::WindowFunctionKind::DENSE_RANK:
		case yaap::WindowFunctionKind::COUNT:
		case yaap::WindowFunctionKind::COUNT_STAR:
			return LogicalType::Bigint();
		case yaap::WindowFunctionKind::AVG:
		{
			if (!args.empty() && args[0] && args[0]->return_type.IsFloatingPoint())
				return LogicalType::Double();
			const int8_t in_scale =
				(!args.empty() && args[0] && args[0]->return_type.id == LogicalTypeId::DECIMAL)
					? args[0]->return_type.scale
					: int8_t{0};
			const uint8_t extra_scale = (in_scale <= 2)
				? uint8_t{4}
				: static_cast<uint8_t>(std::max<int>(0, 6 - static_cast<int>(in_scale)));
			return LogicalType::Decimal(38, static_cast<int8_t>(in_scale + extra_scale));
		}
		case yaap::WindowFunctionKind::SUM:
		{
			if (!args.empty() && args[0])
			{
				const LogicalType &arg_lt = args[0]->return_type;
				if (arg_lt.IsFloatingPoint())
					return LogicalType::Double();
				if (arg_lt.id == LogicalTypeId::DECIMAL)
					return LogicalType::Decimal(38, arg_lt.scale);
				if (arg_lt.IsIntegral() && pg_bound_ret.IsIntegral())
					return LogicalType::Bigint();
			}
			return pg_bound_ret;
		}
		case yaap::WindowFunctionKind::MIN:
		case yaap::WindowFunctionKind::MAX:
		case yaap::WindowFunctionKind::LAG:
		case yaap::WindowFunctionKind::LEAD:
			if (!args.empty() && args[0] && args[0]->return_type.IsValid())
				return args[0]->return_type;
			return pg_bound_ret;
		default:
			return pg_bound_ret;
	}
}

bool
IsExecutorSupportedWindowKind(yaap::WindowFunctionKind k) noexcept
{
	switch (k)
	{
		case yaap::WindowFunctionKind::ROW_NUMBER:
		case yaap::WindowFunctionKind::RANK:
		case yaap::WindowFunctionKind::DENSE_RANK:
		case yaap::WindowFunctionKind::LAG:
		case yaap::WindowFunctionKind::LEAD:
		case yaap::WindowFunctionKind::SUM:
		case yaap::WindowFunctionKind::COUNT:
		case yaap::WindowFunctionKind::COUNT_STAR:
		case yaap::WindowFunctionKind::AVG:
		case yaap::WindowFunctionKind::MIN:
		case yaap::WindowFunctionKind::MAX:
			return true;
		default:
			return false;
	}
}

std::unique_ptr<yaap::BoundConstantExpression>
MakeTypedBoolConst(bool val)
{
	return std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Boolean(val, val ? "true" : "false"));
}

std::unique_ptr<yaap::BoundConstantExpression>
MakeTypedInt32Const(int32_t val)
{
	return std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Integer(val));
}

std::unique_ptr<yaap::BoundFunctionExpression>
MakeNullCheckExpr(bool invert, std::unique_ptr<yaap::Expression> arg)
{
	const NativeKernelId kid = invert ? NativeKernelId::kIsNotNull : NativeKernelId::kIsNull;
	const char *nm = invert ? "is_not_null" : "is_null";
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, nm, {arg->return_type}, LogicalType::Boolean());
	auto fn = std::make_unique<yaap::BoundFunctionExpression>(nm, std::move(bf), LogicalType::Boolean());
	fn->children.push_back(std::move(arg));
	return fn;
}

std::unique_ptr<yaap::BoundFunctionExpression>
MakeBoolNotExpr(std::unique_ptr<yaap::Expression> arg)
{
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		NativeKernelId::kBoolNot, "bool_not", {LogicalType::Boolean()}, LogicalType::Boolean());
	auto fn = std::make_unique<yaap::BoundFunctionExpression>("bool_not", std::move(bf), LogicalType::Boolean());
	fn->children.push_back(std::move(arg));
	return fn;
}

}  // namespace

QueryBinder::QueryBinder(TypeRegistry &type_registry, QueryBinder *parent)
	: type_registry_(type_registry),
	  parent_(parent),
	  referenced_relids_(parent != nullptr ? parent->referenced_relids_ : &owned_referenced_relids_) {}

void
QueryBinder::RecordReferencedRelid(uint32_t relid)
{
	if (relid == 0 || referenced_relids_ == nullptr)
		return;
	if (std::find(referenced_relids_->begin(), referenced_relids_->end(), relid) == referenced_relids_->end())
		referenced_relids_->push_back(relid);
}

::RangeTblEntry *
QueryBinder::GetRte(int rtindex)
{
	if (rtindex <= 0 || rtable_ == nullptr || rtindex > list_length(rtable_))
		throw yaap::UnsupportedQueryException("Var references invalid range table index");
	return static_cast<::RangeTblEntry *>(list_nth(rtable_, rtindex - 1));
}

::RangeTblEntry *
QueryBinder::GetRte(::Var *var)
{
	if (!var)
		throw yaap::UnsupportedQueryException("Null Var in GetRte");
	if (var->varlevelsup == 0)
		return GetRte(var->varno);
	if (!parent_)
		throw yaap::UnsupportedQueryException("Outer query reference without parent QueryBinder");
	Var outer = *var;
	outer.varlevelsup -= 1;
	return parent_->GetRte(&outer);
}

std::string
QueryBinder::GetRteName(int rtindex)
{
	RangeTblEntry *rte = GetRte(rtindex);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(rtindex);
}

std::string
QueryBinder::GetRteName(::Var *var)
{
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(var->varno);
}

std::string
QueryBinder::GetColumnName(::Var *var)
{
	if (var->varattno <= 0)
		throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->colnames && var->varattno <= list_length(rte->eref->colnames))
	{
		Node *col_name = static_cast<Node *>(list_nth(rte->eref->colnames, var->varattno - 1));
		if (col_name != nullptr)
			return strVal(col_name);
	}
	return "col" + std::to_string(var->varattno);
}

yaap::TableIndex
QueryBinder::GenerateTableIndex()
{
	return yaap::TableIndex{next_table_index_++};
}

yaap::ColumnBinding
QueryBinder::BindBaseColumn(::Var *var)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
			return entry.binding;
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->BindBaseColumn(&outer);
	}
	throw yaap::UnsupportedQueryException("Var references range table entry before it is bound");
}

yaap::ColumnBinding
QueryBinder::GetBaseColumnBinding(::Var *var)
{
	return BindBaseColumn(var);
}

bool
QueryBinder::TryLookupRegisteredColumnType(::Var *var, yaap::core::LogicalType &out_lt)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
		{
			out_lt = entry.logical_type;
			return out_lt.IsValid();
		}
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->TryLookupRegisteredColumnType(&outer, out_lt);
	}
	return false;
}

size_t
QueryBinder::EstimateBaseCardinality(::RangeTblEntry *rte)
{
	if (rte->rtekind != RTE_RELATION || !OidIsValid(rte->relid))
		return 0;
	Relation rel = relation_open(rte->relid, NoLock);
	if (rel == nullptr)
		return 0;
	BlockNumber pages = 0;
	double reltuples = 0;
	double allvisfrac = 0;
	estimate_rel_size(rel, nullptr, &pages, &reltuples, &allvisfrac);
	relation_close(rel, NoLock);
	if (reltuples <= 0)
		return 0;
	return std::max<size_t>(1, static_cast<size_t>(std::ceil(reltuples)));
}

void
QueryBinder::RegisterOutputBindings(int rtindex, ::RangeTblEntry *rte, yaap::LogicalOperator *plan)
{
	if (!rte || !plan)
		return;
	auto outputs = CollectProducedOutputs(plan);
	if (!outputs.empty())
	{
		for (size_t idx = 0; idx < outputs.size(); ++idx)
			pg_bindings_.push_back(PgBoundColumnEntry{
				PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
				outputs[idx].binding,
				outputs[idx].logical_type});
		return;
	}
	if (rte->eref && rte->eref->colnames)
	{
		yaap::LogicalOperator *producer = SkipTransparentOperators(plan);
		if (producer && producer->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			auto *get = static_cast<yaap::LogicalGet *>(producer);
			const size_t column_count = list_length(rte->eref->colnames);
			for (size_t idx = 0; idx < column_count; ++idx)
			{
				const LogicalType lt = idx < get->output_types.size()
					? get->output_types[idx].logical_type
					: LogicalType::Invalid();
				pg_bindings_.push_back(PgBoundColumnEntry{
					PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
					yaap::ColumnBinding{get->table_index, yaap::ProjectionIndex{idx}},
					lt});
			}
		}
	}
}

void
QueryBinder::PropagateUnaryCardinality(yaap::LogicalOperator &op)
{
	if (op.children.size() == 1 && op.children[0] != nullptr)
		op.estimated_cardinality = op.children[0]->estimated_cardinality;
}

void
QueryBinder::PropagateCrossProductCardinality(yaap::LogicalCrossProduct &op)
{
	if (op.children.size() != 2)
		return;
	const size_t l = op.children[0]->estimated_cardinality;
	const size_t r = op.children[1]->estimated_cardinality;
	op.estimated_cardinality = (l == 0 || r == 0) ? 0 : l * r;
}

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstDatum(uint32_t type_oid,
							int32_t typmod,
							uint32_t collid,
							uintptr_t datum_bits,
							bool is_null)
{
	const Datum value = static_cast<Datum>(datum_bits);
	if (static_cast<Oid>(type_oid) == UNKNOWNOID)
	{
		LogicalType lt = LogicalType::Varchar(
			collid, yaap::core::kCapPassThroughSafe | yaap::core::kCapByteHashEq | yaap::core::kCapByteOrderable);
		if (is_null)
			return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(lt));
		const char *cstr = DatumGetCString(value);
		return std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Varchar(std::string(cstr != nullptr ? cstr : ""), lt));
	}

	TypeBindResult tb = TypeBinder::BindType(type_oid, typmod, collid, type_registry_);
	if (is_null)
		return std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(tb.logical_type));

	LogicalType lt = tb.logical_type;
	std::string text_val;
	if (tb.canonical_oid == BOOLOID)
	{
		text_val = DatumGetBool(value) ? "true" : "false";
	}
	else
	{
		Oid out_fn = InvalidOid;
		bool is_varlena = false;
		getTypeOutputInfo(static_cast<Oid>(tb.canonical_oid), &out_fn, &is_varlena);
		if (OidIsValid(out_fn))
		{
			char *printed = OidOutputFunctionCall(out_fn, value);
			if (printed != nullptr)
			{
				text_val.assign(printed);
				pfree(printed);
			}
		}
	}

	auto out = std::make_unique<yaap::BoundConstantExpression>(text_val, false, lt);

	switch (lt.id)
	{
		case LogicalTypeId::BOOLEAN:
			out->val.SetInt64(DatumGetBool(value) ? 1 : 0);
			break;
		case LogicalTypeId::TINYINT:
			out->val.SetInt64(static_cast<int64_t>(static_cast<uint8_t>(DatumGetChar(value))));
			break;
		case LogicalTypeId::SMALLINT:
			out->val.SetInt64(DatumGetInt16(value));
			break;
		case LogicalTypeId::INTEGER:
			out->val.SetInt64(DatumGetInt32(value));
			break;
		case LogicalTypeId::DATE:
			out->val.SetInt64(DatumGetDateADT(value));
			break;
		case LogicalTypeId::UINTEGER:
			out->val.SetInt64(static_cast<int64_t>(static_cast<uint32_t>(DatumGetUInt32(value))));
			break;
		case LogicalTypeId::BIGINT:
			out->val.SetInt64(DatumGetInt64(value));
			break;
		case LogicalTypeId::TIME:
			out->val.SetInt64(DatumGetTimeADT(value));
			break;
		case LogicalTypeId::TIMESTAMP:
			out->val.SetInt64(DatumGetTimestamp(value));
			break;
		case LogicalTypeId::TIMESTAMPTZ:
			out->val.SetInt64(DatumGetTimestampTz(value));
			break;
		case LogicalTypeId::REAL:
			out->val.SetFloat64(static_cast<double>(DatumGetFloat4(value)));
			break;
		case LogicalTypeId::DOUBLE:
			out->val.SetFloat64(DatumGetFloat8(value));
			break;
		case LogicalTypeId::DECIMAL:
		{
			struct varlena *raw_vl = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
			if (raw_vl == nullptr)
				throw yaap::UnsupportedQueryException("Unsupported query shape: null NUMERIC constant");
			struct varlena *packed_vl = VARATT_IS_EXTENDED(raw_vl) ? PG_DETOAST_DATUM_PACKED(value) : raw_vl;
			Datum unpacked_datum = PointerGetDatum(packed_vl);
			struct PackedCleanup {
				struct varlena *raw;
				struct varlena *packed;
				~PackedCleanup() { if (packed != nullptr && packed != raw) pfree(packed); }
			} cleanup{raw_vl, packed_vl};

			if (pg_yaap::VolVecNumericIsSpecial(packed_vl))
			{
				/*
				 * NaN / Infinity have no digits.  Like any NUMERIC constant they
				 * take the type it is cast to; an unconstrained one is the default
				 * DECIMAL(18, 3).  The value is the code of the special value in
				 * the bank of that type (see types/decimal.hpp).
				 */
				const int sign = yaap::adapter::postgres::PgNumericInfinitySign(packed_vl);
				if (lt.physical_type == yaap::core::PhysicalType::INT128)
				{
					out->val.SetInt128(sign > 0 ? yaap::core::kDecimalInfinity
									 : (sign < 0) ? yaap::core::kDecimalNegInfinity
												  : yaap::core::kDecimalNaN);
				}
				else
				{
					out->val.SetInt64(sign > 0 ? yaap::core::kDecimal64Infinity
									 : (sign < 0) ? yaap::core::kDecimal64NegInfinity
												  : yaap::core::kDecimal64NaN);
				}
				break;
			}
			if (tb.canonical_typmod < VARHDRSZ)
			{
				const int actual_dscale = pg_yaap::VolVecNumericDscale(packed_vl);
				if (actual_dscale < 0 || actual_dscale > 18)
					throw yaap::UnsupportedQueryException("Unsupported query shape: NUMERIC constant scale out of range");
				lt.scale = static_cast<int8_t>(actual_dscale);
				out->val.SetType(lt);
				out->return_type = lt;
			}
			core::NumericWideInt cw{};
			if (!pg_yaap::TryFastNumericToScaledWideInt(unpacked_datum, lt.scale, &cw))
				throw yaap::UnsupportedQueryException("Unsupported query shape: NUMERIC constant exceeds 128-bit precision");
			out->val.SetInt128(cw);
			/* The 64-bit bank reserves INT64_MIN, INT64_MAX and three special codes:
			 * a finite constant that does not fit DecimalFitsBank64 goes to the
			 * 128-bit bank. */
			if (core::DecimalFitsBank64(cw))
			{
				out->val.SetInt64(static_cast<int64_t>(cw));
			}
			else
			{
				lt.precision = 38;
				lt.physical_type = PhysicalType::INT128;
				out->val.SetType(lt);
				out->return_type = lt;
			}
			break;
		}
		case LogicalTypeId::VARCHAR:
		case LogicalTypeId::BPCHAR:
		case LogicalTypeId::VARBINARY:
		{
			struct varlena *raw = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
			struct varlena *packed = PG_DETOAST_DATUM_PACKED(value);
			out->val.SetRawBytes(std::string(VARDATA_ANY(packed), VARSIZE_ANY_EXHDR(packed)));
			if (packed != raw)
				pfree(packed);
			break;
		}
		case LogicalTypeId::UUID:
		{
			pg_uuid_t *u = DatumGetUUIDP(value);
			out->val.SetRawBytes(std::string(reinterpret_cast<const char *>(u->data), UUID_LEN));
			break;
		}
		case LogicalTypeId::INTERVAL:
		case LogicalTypeId::TIMETZ:
		{
			const uint16_t flen = (tb.codec.fixed_len > 0) ? tb.codec.fixed_len : lt.fixed_byte_len;
			if (flen > 0)
				out->val.SetRawBytes(std::string(DatumGetPointer(value), flen));
			break;
		}
		case LogicalTypeId::EXTERNAL:
		{
			if (tb.codec.kind == PgCodecKind::kName)
			{
				const char *s = NameStr(*DatumGetName(value));
				out->val.SetRawBytes(std::string(s, strnlen(s, NAMEDATALEN)));
			}
			else if (tb.codec.kind == PgCodecKind::kUInt32Oid)
			{
				out->val.SetInt64(static_cast<int64_t>(static_cast<uint32_t>(DatumGetObjectId(value))));
			}
			else if (tb.codec.kind == PgCodecKind::kByValPassThrough)
			{
				int64_t iv = 0;
				if (tb.codec.byval_len == 1) iv = static_cast<int8_t>(DatumGetUInt8(value));
				else if (tb.codec.byval_len == 2) iv = DatumGetInt16(value);
				else if (tb.codec.byval_len == 4) iv = DatumGetInt32(value);
				else iv = DatumGetInt64(value);
				out->val.SetInt64(iv);
			}
			else if (tb.codec.kind == PgCodecKind::kFixedPassThrough)
			{
				out->val.SetRawBytes(std::string(DatumGetPointer(value), tb.codec.fixed_len));
			}
			else if (tb.codec.kind == PgCodecKind::kVarlenaPassThrough)
			{
				struct varlena *raw = reinterpret_cast<struct varlena *>(DatumGetPointer(value));
				struct varlena *packed = PG_DETOAST_DATUM_PACKED(value);
				out->val.SetRawBytes(std::string(VARDATA_ANY(packed), VARSIZE_ANY_EXHDR(packed)));
				if (packed != raw)
					pfree(packed);
			}
			else if (tb.codec.kind == PgCodecKind::kCString)
			{
				const char *s = DatumGetCString(value);
				out->val.SetRawBytes(std::string(s != nullptr ? s : ""));
			}
			break;
		}
		default:
			break;
	}

	return out;
}

std::unique_ptr<yaap::BoundConstantExpression>
QueryBinder::BindConstNode(const ::Const *con)
{
	return BindConstDatum(
		static_cast<uint32_t>(con->consttype),
		con->consttypmod,
		static_cast<uint32_t>(con->constcollid),
		static_cast<uintptr_t>(con->constvalue),
		con->constisnull);
}

std::unique_ptr<yaap::Expression>
QueryBinder::BindExpression(::Node *pg_expr)
{
	if (!pg_expr)
		return nullptr;

	if (IsA(pg_expr, Var))
	{
		Var *var = reinterpret_cast<Var *>(pg_expr);
		RangeTblEntry *rte = GetRte(var);
		if (Node *gexpr = pg_yaap_compat_rte_group_expr(rte, var->varattno))
			return BindExpression(gexpr);

		if (var->varattno <= 0)
			throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");

		LogicalType var_lt = TypeBinder::BindType(
			static_cast<uint32_t>(var->vartype),
			var->vartypmod,
			static_cast<uint32_t>(var->varcollid),
			type_registry_).logical_type;
		if (var->vartypmod < VARHDRSZ && var_lt.id == LogicalTypeId::DECIMAL)
		{
			LogicalType reg_lt;
			if (TryLookupRegisteredColumnType(var, reg_lt) && reg_lt.id == LogicalTypeId::DECIMAL)
				var_lt = reg_lt;
		}

		auto result = std::make_unique<yaap::BoundColumnRefExpression>(
			GetBaseColumnBinding(var),
			GetRteName(var),
			GetColumnName(var),
			var_lt);
		if (rte != nullptr && rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
		{
			Relation relation = RelationIdGetRelation(rte->relid);
			if (relation != nullptr)
			{
				TupleDesc desc = RelationGetDescr(relation);
				if (var->varattno <= desc->natts)
					result->not_null = TupleDescAttr(desc, var->varattno - 1)->attnotnull;
				RelationClose(relation);
			}
		}
		return result;
	}

	if (IsA(pg_expr, FuncExpr))
	{
		FuncExpr *func = reinterpret_cast<FuncExpr *>(pg_expr);
		if (func->funcretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning function");

		const std::string function_name = LookupProcNameStr(func->funcid);
		if (GetDatabaseEncoding() == PG_UTF8 && IsPrefixSliceFunc(function_name, func->args))
		{
			auto base_expr = BindExpression(static_cast<::Node *>(list_nth(func->args, 0)));
			auto len_expr = BindExpression(static_cast<::Node *>(list_nth(func->args, 2)));
			if (!base_expr || !len_expr)
				throw yaap::UnsupportedQueryException("Failed to bind substring prefix arguments");
			const LogicalType ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(func->funcresulttype),
				exprTypmod(pg_expr),
				static_cast<uint32_t>(func->funccollid),
				type_registry_).logical_type;
			auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kStrPrefixSlice, "prefix_slice",
				{base_expr->return_type, len_expr->return_type},
				ret_lt);
			auto prefix_expr = std::make_unique<yaap::BoundFunctionExpression>(
				"prefix_slice", std::move(bf), ret_lt);
			prefix_expr->children.push_back(std::move(base_expr));
			prefix_expr->children.push_back(std::move(len_expr));
			return prefix_expr;
		}

		/* Preserve lightweight constant cast folding for numeric/int literals when safe in range */
		if (list_length(func->args) == 1 && IsA(linitial(func->args), Const))
		{
			Const *c0 = static_cast<Const *>(linitial(func->args));
			if ((func->funcid == F_NUMERIC_INT2 ||
				 func->funcid == F_NUMERIC_INT4 ||
				 func->funcid == F_NUMERIC_INT8) &&
				!c0->constisnull &&
				exprTypmod(pg_expr) < VARHDRSZ &&
				(c0->consttype == INT2OID || c0->consttype == INT4OID || c0->consttype == INT8OID))
			{
				const int64_t v = (c0->consttype == INT2OID)
					? static_cast<int64_t>(DatumGetInt16(c0->constvalue))
					: (c0->consttype == INT4OID
						? static_cast<int64_t>(DatumGetInt32(c0->constvalue))
						: DatumGetInt64(c0->constvalue));
				constexpr int64_t kDec18Max = INT64CONST(999999999999999999);
				if (v >= -kDec18Max && v <= kDec18Max)
				{
					const LogicalType lt = LogicalType::Decimal(18, 0);
					auto ce = std::make_unique<yaap::BoundConstantExpression>(
						std::to_string(v), false, lt);
					ce->val.SetInt128(yaap::core::WideIntFromInt64(v));
					ce->val.SetInt64(v);
					return ce;
				}
				else
				{
					const LogicalType lt = LogicalType::Decimal(38, 0);
					auto ce = std::make_unique<yaap::BoundConstantExpression>(
						std::to_string(v), false, lt);
					ce->val.SetInt128(yaap::core::WideIntFromInt64(v));
					return ce;
				}
			}
			if ((func->funcid == F_INT8_INT4 || func->funcid == F_INT8_INT2) &&
				!c0->constisnull && (c0->consttype == INT4OID || c0->consttype == INT2OID))
			{
				const int64_t v = (c0->consttype == INT2OID)
					? static_cast<int64_t>(DatumGetInt16(c0->constvalue))
					: static_cast<int64_t>(DatumGetInt32(c0->constvalue));
				return BindConstDatum(INT8OID, -1, InvalidOid, static_cast<uintptr_t>(Int64GetDatum(v)), false);
			}
			if (func->funcid == F_INT4_INT2 &&
				!c0->constisnull && c0->consttype == INT2OID)
			{
				const int32_t v = static_cast<int32_t>(DatumGetInt16(c0->constvalue));
				return BindConstDatum(INT4OID, -1, InvalidOid, static_cast<uintptr_t>(Int32GetDatum(v)), false);
			}
		}

		std::vector<std::unique_ptr<yaap::Expression>> translated_args;
		ListCell *lc;
		foreach(lc, func->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind FuncExpr argument");
			translated_args.push_back(std::move(ch));
		}

		return FunctionBinder::BindFuncExpr(
			static_cast<uint32_t>(func->funcid),
			static_cast<uint32_t>(func->funcresulttype),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(func->funccollid),
			static_cast<uint32_t>(func->inputcollid),
			std::move(translated_args),
			type_registry_);
	}

	if (IsA(pg_expr, OpExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		if (op->opretset)
			throw yaap::UnsupportedQueryException("Unsupported query shape: set-returning operator");
		set_opfuncid(op);

		const std::string op_name = LookupOpNameStr(op->opno);
		std::vector<std::unique_ptr<yaap::Expression>> args;
		ListCell *lc;
		foreach(lc, op->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind OpExpr argument");
			args.push_back(std::move(ch));
		}

		/* Fold constant date +/- interval and date +/- int expressions cleanly at bind time */
		if (args.size() == 2 &&
			args[0]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			args[1]->type == yaap::ExpressionType::BOUND_CONSTANT &&
			(op_name == "+" || op_name == "-" || op_name == "*"))
		{
			const auto *lhs = static_cast<const yaap::BoundConstantExpression *>(args[0].get());
			const auto *rhs = static_cast<const yaap::BoundConstantExpression *>(args[1].get());
			if (!lhs->IsNull() && !rhs->IsNull())
			{
				const bool is_add = (op_name == "+");
				if (is_add || op_name == "-")
				{
					const bool l_iv = (lhs->return_type.id == LogicalTypeId::INTERVAL ||
									   (lhs->return_type.id == LogicalTypeId::EXTERNAL &&
										type_registry_.Find(lhs->return_type.ext_handle) &&
										type_registry_.Find(lhs->return_type.ext_handle)->host_type_tag == INTERVALOID));
					const bool r_iv = (rhs->return_type.id == LogicalTypeId::INTERVAL ||
									   (rhs->return_type.id == LogicalTypeId::EXTERNAL &&
										type_registry_.Find(rhs->return_type.ext_handle) &&
										type_registry_.Find(rhs->return_type.ext_handle)->host_type_tag == INTERVALOID));
					if (lhs->return_type.id == LogicalTypeId::DATE && r_iv)
					{
						Oid out_oid = InvalidOid;
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntervalConst(lhs->Text().c_str(), rhs->Text().c_str(), is_add, out_oid, out_d))
							return BindConstDatum(out_oid, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (is_add && l_iv && rhs->return_type.id == LogicalTypeId::DATE)
					{
						Oid out_oid = InvalidOid;
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntervalConst(rhs->Text().c_str(), lhs->Text().c_str(), true, out_oid, out_d))
							return BindConstDatum(out_oid, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (lhs->return_type.id == LogicalTypeId::DATE && rhs->return_type.IsIntegral() && rhs->val.HasInt64())
					{
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntConst(lhs->Text().c_str(), rhs->val.GetInt64(), is_add, out_d))
							return BindConstDatum(DATEOID, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
					else if (is_add && lhs->return_type.IsIntegral() && lhs->val.HasInt64() && rhs->return_type.id == LogicalTypeId::DATE)
					{
						Datum out_d = (Datum) 0;
						if (TryFoldDateIntConst(rhs->Text().c_str(), lhs->val.GetInt64(), true, out_d))
							return BindConstDatum(DATEOID, -1, InvalidOid, static_cast<uintptr_t>(out_d), false);
					}
				}
				if (lhs->val.HasInt64() && rhs->val.HasInt64() &&
					(op->opresulttype == INT2OID || op->opresulttype == INT4OID || op->opresulttype == INT8OID))
				{
					int64_t res = 0;
					bool ov = false;
					if (op_name == "+") ov = __builtin_add_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					else if (op_name == "-") ov = __builtin_sub_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					else ov = __builtin_mul_overflow(lhs->val.GetInt64(), rhs->val.GetInt64(), &res);
					if (!ov)
					{
						if (op->opresulttype == INT2OID &&
							res >= std::numeric_limits<int16_t>::min() &&
							res <= std::numeric_limits<int16_t>::max())
							return BindConstDatum(INT2OID, -1, InvalidOid, static_cast<uintptr_t>(Int16GetDatum(static_cast<int16>(res))), false);
						if (op->opresulttype == INT4OID &&
							res >= std::numeric_limits<int32_t>::min() &&
							res <= std::numeric_limits<int32_t>::max())
							return BindConstDatum(INT4OID, -1, InvalidOid, static_cast<uintptr_t>(Int32GetDatum(static_cast<int32>(res))), false);
						if (op->opresulttype == INT8OID)
							return BindConstDatum(INT8OID, -1, InvalidOid, static_cast<uintptr_t>(Int64GetDatum(res)), false);
					}
				}
			}
		}

		return FunctionBinder::BindOpExpr(
			op_name.c_str(),
			static_cast<uint32_t>(op->opfuncid),
			static_cast<uint32_t>(op->opresulttype),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(op->opcollid),
			static_cast<uint32_t>(op->inputcollid),
			std::move(args),
			type_registry_);
	}

	if (IsA(pg_expr, DistinctExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		set_opfuncid(op);
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported DistinctExpr arity");

		std::vector<std::unique_ptr<yaap::Expression>> eq_args;
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 0))));
		eq_args.push_back(BindExpression(static_cast<::Node *>(list_nth(op->args, 1))));
		if (!eq_args[0] || !eq_args[1])
			throw yaap::UnsupportedQueryException("Failed to bind DistinctExpr operands");

		auto eq_expr = FunctionBinder::BindOpExpr(
			"=",
			static_cast<uint32_t>(op->opfuncid),
			BOOLOID,
			-1,
			InvalidOid,
			static_cast<uint32_t>(op->inputcollid),
			std::move(eq_args),
			type_registry_);
		if (auto *fn = dynamic_cast<yaap::BoundFunctionExpression *>(eq_expr.get()))
		{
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
				case NativeKernelId::kCmpBytesEqNe:
					fn->function_name = "is_distinct";
					fn->bound_fn.bind_data = core::KernelBindData::Cmp(CmpKind::IS_DISTINCT);
					return eq_expr;
				default:
					break;
			}
			if (ExpressionContainsSubquery(fn))
				throw yaap::UnsupportedQueryException("Unsupported subquery inside host DistinctExpr");
			auto lhs_c1 = fn->children[0]->Copy();
			auto rhs_c1 = fn->children[1]->Copy();
			auto lhs_c2 = fn->children[0]->Copy();
			auto rhs_c2 = fn->children[1]->Copy();

			auto both_null = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
			both_null->children.push_back(MakeNullCheckExpr(false, std::move(lhs_c1)));
			both_null->children.push_back(MakeNullCheckExpr(false, std::move(rhs_c1)));

			auto one_null = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
			one_null->children.push_back(MakeNullCheckExpr(false, std::move(lhs_c2)));
			one_null->children.push_back(MakeNullCheckExpr(false, std::move(rhs_c2)));

			auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
			case_expr->case_checks.push_back(yaap::CaseCheck{std::move(both_null), MakeTypedBoolConst(false)});
			case_expr->case_checks.push_back(yaap::CaseCheck{std::move(one_null), MakeTypedBoolConst(true)});
			case_expr->else_expr = MakeBoolNotExpr(std::move(eq_expr));
			return case_expr;
		}
		throw yaap::UnsupportedQueryException("Unsupported DistinctExpr binding");
	}

	if (IsA(pg_expr, NullIfExpr))
	{
		OpExpr *op = reinterpret_cast<OpExpr *>(pg_expr);
		set_opfuncid(op);
		if (list_length(op->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported NullIfExpr arity");

		auto a = BindExpression(static_cast<::Node *>(list_nth(op->args, 0)));
		auto b = BindExpression(static_cast<::Node *>(list_nth(op->args, 1)));
		if (!a || !b)
			throw yaap::UnsupportedQueryException("Failed to bind NullIfExpr operands");
		if (ExpressionContainsSubquery(a.get()))
			throw yaap::UnsupportedQueryException("Unsupported subquery inside NullIfExpr");

		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(exprType(pg_expr)),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(exprCollation(pg_expr)),
			type_registry_).logical_type;
		if (exprTypmod(pg_expr) < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, {a.get()});

		auto a_else = CastOrAdoptType(a->Copy(), ret_lt, type_registry_);
		std::vector<std::unique_ptr<yaap::Expression>> eq_args;
		eq_args.push_back(std::move(a));
		eq_args.push_back(std::move(b));
		auto cond = FunctionBinder::BindOpExpr(
			"=",
			static_cast<uint32_t>(op->opfuncid),
			BOOLOID,
			-1,
			InvalidOid,
			static_cast<uint32_t>(op->inputcollid),
			std::move(eq_args),
			type_registry_);

		auto null_res = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Null(ret_lt));
		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(ret_lt);
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(cond), std::move(null_res)});
		case_expr->else_expr = std::move(a_else);
		return case_expr;
	}

	if (IsA(pg_expr, BoolExpr))
	{
		BoolExpr *b = reinterpret_cast<BoolExpr *>(pg_expr);
		yaap::ConjunctionKind kind = yaap::ConjunctionKind::AND;
		switch (b->boolop)
		{
			case AND_EXPR: kind = yaap::ConjunctionKind::AND; break;
			case OR_EXPR:  kind = yaap::ConjunctionKind::OR;  break;
			case NOT_EXPR: kind = yaap::ConjunctionKind::NOT; break;
			default:
				throw yaap::UnsupportedQueryException("Unsupported BoolExpr operator");
		}
		auto bool_expr = std::make_unique<yaap::BoundConjunctionExpression>(kind);
		ListCell *lc;
		foreach(lc, b->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind BoolExpr argument");
			bool_expr->children.push_back(std::move(ch));
		}
		return bool_expr;
	}

	if (IsA(pg_expr, ScalarArrayOpExpr))
	{
		ScalarArrayOpExpr *saop = reinterpret_cast<ScalarArrayOpExpr *>(pg_expr);
		if (list_length(saop->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr arity");

		auto lhs = BindExpression(static_cast<::Node *>(linitial(saop->args)));
		if (!lhs)
			throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr LHS");

		::Node *rhs_node = static_cast<::Node *>(lsecond(saop->args));
		std::vector<std::unique_ptr<yaap::BoundConstantExpression>> elems;

		if (rhs_node != nullptr && IsA(rhs_node, Const))
		{
			Const *con = reinterpret_cast<Const *>(rhs_node);
			if (con->constisnull)
				return std::make_unique<yaap::BoundConstantExpression>(
					yaap::core::Value::Null(LogicalType::Boolean()));
			Oid elem_type = get_element_type(con->consttype);
			if (!OidIsValid(elem_type))
				throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr non-array RHS");
			int16 typlen = 0;
			bool typbyval = false;
			char typalign = 0;
			get_typlenbyvalalign(elem_type, &typlen, &typbyval, &typalign);
			Datum *datums = nullptr;
			bool *nulls = nullptr;
			int nelems = 0;
			deconstruct_array(DatumGetArrayTypeP(con->constvalue),
							  elem_type, typlen, typbyval, typalign,
							  &datums, &nulls, &nelems);
			elems.reserve(static_cast<size_t>(nelems));
			for (int i = 0; i < nelems; ++i)
				elems.push_back(BindConstDatum(
					static_cast<uint32_t>(elem_type),
					-1,
					static_cast<uint32_t>(saop->inputcollid),
					static_cast<uintptr_t>(datums[i]),
					nulls[i]));
		}
		else
		{
			::ArrayExpr *arr = nullptr;
			if (rhs_node != nullptr && IsA(rhs_node, ArrayExpr))
				arr = reinterpret_cast<ArrayExpr *>(rhs_node);
			else if (rhs_node != nullptr && IsA(rhs_node, ArrayCoerceExpr))
			{
				auto *ac = reinterpret_cast<ArrayCoerceExpr *>(rhs_node);
				if (ac->arg != nullptr && IsA(ac->arg, ArrayExpr))
					arr = reinterpret_cast<ArrayExpr *>(ac->arg);
			}
			if (arr == nullptr)
				throw yaap::UnsupportedQueryException("Unsupported non-constant ScalarArrayOpExpr RHS");

			ListCell *lc;
			foreach(lc, arr->elements)
			{
				auto ec = BindExpression(static_cast<::Node *>(lfirst(lc)));
				if (!ec || ec->type != yaap::ExpressionType::BOUND_CONSTANT)
					throw yaap::UnsupportedQueryException("Unsupported non-constant element inside IN/ANY/ALL array");
				elems.push_back(static_cast<yaap::BoundConstantExpression *>(ec.get())->Clone());
			}
		}

		if (elems.empty())
			return MakeTypedBoolConst(!saop->useOr);

		if (elems.size() > 65536 || ExpressionContainsSubquery(lhs.get()))
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr exceeds rewrite threshold or contains subquery");

		const std::string opname = LookupOpNameStr(saop->opno);
		const Oid opfuncid = get_opcode(saop->opno);
		if (opname.empty() || !OidIsValid(opfuncid))
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr missing operator proc");

		const yaap::BoundColumnRefExpression *base = nullptr;
		int prefix_len = 0;
		if (saop->useOr && opname == "=" && GetDatabaseEncoding() == PG_UTF8 &&
			IsPrefixSliceExpr(lhs.get(), base, prefix_len))
		{
			bool prefix_ok = true;
			for (const auto &c : elems)
			{
				if (c->IsNull() || static_cast<int>(c->Text().size()) != prefix_len)
				{
					prefix_ok = false;
					break;
				}
			}
			if (prefix_ok)
			{
				auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
				for (const auto &c : elems)
					disj->children.push_back(BuildPrefixLikePredicate(*base, c->Text()));
				return (disj->children.size() == 1) ? std::move(disj->children[0]) : std::move(disj);
			}
		}

		auto conj = std::make_unique<yaap::BoundConjunctionExpression>(
			saop->useOr ? yaap::ConjunctionKind::OR : yaap::ConjunctionKind::AND);
		for (size_t i = 0; i < elems.size(); ++i)
		{
			auto lhs_copy = (i + 1 == elems.size()) ? std::move(lhs) : lhs->Copy();
			if (!lhs_copy)
				throw yaap::UnsupportedQueryException("Failed to clone LHS for ScalarArrayOpExpr");
			std::vector<std::unique_ptr<yaap::Expression>> cmp_args;
			cmp_args.push_back(std::move(lhs_copy));
			cmp_args.push_back(std::move(elems[i]));
			conj->children.push_back(FunctionBinder::BindOpExpr(
				opname.c_str(),
				static_cast<uint32_t>(opfuncid),
				BOOLOID,
				-1,
				InvalidOid,
				static_cast<uint32_t>(saop->inputcollid),
				std::move(cmp_args),
				type_registry_));
		}
		return (conj->children.size() == 1) ? std::move(conj->children[0]) : std::move(conj);
	}

	if (IsA(pg_expr, NullTest))
	{
		NullTest *test = reinterpret_cast<NullTest *>(pg_expr);
		if (test->argisrow)
			throw yaap::UnsupportedQueryException("Unsupported row-level NullTest");
		auto child_expr = BindExpression(reinterpret_cast<::Node *>(test->arg));
		if (!child_expr)
			throw yaap::UnsupportedQueryException("Failed to bind NullTest operand");
		return MakeNullCheckExpr(test->nulltesttype != IS_NULL, std::move(child_expr));
	}

	if (IsA(pg_expr, BooleanTest))
	{
		BooleanTest *test = reinterpret_cast<BooleanTest *>(pg_expr);
		auto arg = BindExpression(reinterpret_cast<::Node *>(test->arg));
		if (!arg)
			throw yaap::UnsupportedQueryException("Failed to bind BooleanTest operand");

		switch (test->booltesttype)
		{
			case IS_UNKNOWN:
				return MakeNullCheckExpr(false, std::move(arg));
			case IS_NOT_UNKNOWN:
				return MakeNullCheckExpr(true, std::move(arg));
			case IS_TRUE:
			case IS_NOT_TRUE:
			{
				const bool is_true = (test->booltesttype == IS_TRUE);
				auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
				c->case_checks.push_back(yaap::CaseCheck{std::move(arg), MakeTypedBoolConst(is_true)});
				c->else_expr = MakeTypedBoolConst(!is_true);
				return c;
			}
			case IS_FALSE:
			case IS_NOT_FALSE:
			{
				if (ExpressionContainsSubquery(arg.get()))
					throw yaap::UnsupportedQueryException("Unsupported subquery inside IS FALSE/IS NOT FALSE");
				const bool is_false = (test->booltesttype == IS_FALSE);
				auto arg_copy = arg->Copy();
				auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
				c->case_checks.push_back(yaap::CaseCheck{
					MakeNullCheckExpr(false, std::move(arg)),
					MakeTypedBoolConst(!is_false)});
				c->case_checks.push_back(yaap::CaseCheck{
					std::move(arg_copy),
					MakeTypedBoolConst(!is_false)});
				c->else_expr = MakeTypedBoolConst(is_false);
				return c;
			}
		}
	}

	if (IsA(pg_expr, ArrayExpr))
	{
		ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(pg_expr);
		if (arr->multidims)
			throw yaap::UnsupportedQueryException("Unsupported multidimensional ArrayExpr");

		const int n = list_length(arr->elements);
		std::vector<Const *> const_elems;
		const_elems.reserve(static_cast<size_t>(n));
		ListCell *lc;
		foreach(lc, arr->elements)
		{
			::Node *elem = static_cast<::Node *>(lfirst(lc));
			if (elem != nullptr && IsA(elem, RelabelType))
				elem = reinterpret_cast<::Node *>(reinterpret_cast<RelabelType *>(elem)->arg);
			if (elem == nullptr || !IsA(elem, Const))
				throw yaap::UnsupportedQueryException("Unsupported non-constant ArrayExpr");
			const_elems.push_back(reinterpret_cast<Const *>(elem));
		}

		int16 typlen = 0;
		bool typbyval = false;
		char typalign = 0;
		get_typlenbyvalalign(arr->element_typeid, &typlen, &typbyval, &typalign);

		Datum *datums = static_cast<Datum *>(palloc0(sizeof(Datum) * std::max(1, n)));
		bool *nulls = static_cast<bool *>(palloc0(sizeof(bool) * std::max(1, n)));
		for (int i = 0; i < n; ++i)
		{
			datums[i] = const_elems[static_cast<size_t>(i)]->constvalue;
			nulls[i] = const_elems[static_cast<size_t>(i)]->constisnull;
		}
		int dim = n;
		int lbound = 1;
		ArrayType *pg_arr = (n == 0)
			? construct_empty_array(arr->element_typeid)
			: construct_md_array(datums, nulls, 1, &dim, &lbound,
								 arr->element_typeid, typlen, typbyval, typalign);
		pfree(datums);
		pfree(nulls);
		return BindConstDatum(
			static_cast<uint32_t>(arr->array_typeid),
			-1,
			static_cast<uint32_t>(arr->array_collid),
			static_cast<uintptr_t>(PointerGetDatum(pg_arr)),
			false);
	}

	if (IsA(pg_expr, RelabelType))
	{
		RelabelType *relabel = reinterpret_cast<RelabelType *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(relabel->arg));
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(relabel->resulttype),
			relabel->resulttypmod,
			static_cast<uint32_t>(relabel->resultcollid),
			type_registry_).logical_type;
		/*
		 * A RelabelType is a no-op on the value.  The parser wraps every domain
		 * column passed where its base type is expected in one, so a domain over
		 * NUMERIC(p,s) arrives as DECIMAL(p,s) relabelled to the unconstrained
		 * NUMERIC.  PostgreSQL keeps the value's digits, so keep the operand's
		 * own type and let the column behave exactly like a plain NUMERIC(p,s)
		 * column: retagging it as DECIMAL(18,3) used to reinterpret the scaled
		 * integer at another scale (values off by a power of ten), and rescaling
		 * would round away digits beyond scale 3.
		 */
		if (inner->return_type.id == LogicalTypeId::DECIMAL && dst.id == LogicalTypeId::DECIMAL)
			return inner;
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			inner->return_type = dst;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
			return inner;
		}
		return FunctionBinder::MakeExplicitCast(std::move(inner), dst, type_registry_);
	}

	if (IsA(pg_expr, CoerceViaIO))
	{
		CoerceViaIO *coercion = reinterpret_cast<CoerceViaIO *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(coercion->arg));
		if (!inner)
			return nullptr;
		const Oid src_oid = coercion->arg ? exprType(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		const int32 src_tm = coercion->arg ? exprTypmod(reinterpret_cast<::Node *>(coercion->arg)) : -1;
		const Oid src_coll = coercion->arg ? exprCollation(reinterpret_cast<::Node *>(coercion->arg)) : InvalidOid;
		return FunctionBinder::BindCoerceViaIO(
			std::move(inner),
			static_cast<uint32_t>(src_oid), src_tm, static_cast<uint32_t>(src_coll),
			static_cast<uint32_t>(coercion->resulttype), -1,
			static_cast<uint32_t>(coercion->resultcollid),
			type_registry_);
	}

	if (IsA(pg_expr, CoerceToDomain))
	{
		CoerceToDomain *ctd = reinterpret_cast<CoerceToDomain *>(pg_expr);
		if (DomainHasConstraints(ctd->resulttype))
			throw yaap::UnsupportedQueryException("Unsupported query shape: CoerceToDomain with constraints");
		auto inner = BindExpression(reinterpret_cast<::Node *>(ctd->arg));
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(ctd->resulttype),
			ctd->resulttypmod,
			static_cast<uint32_t>(ctd->resultcollid),
			type_registry_).logical_type;
		return CastOrAdoptType(std::move(inner), dst, type_registry_);
	}

	if (IsA(pg_expr, CollateExpr))
	{
		CollateExpr *collate = reinterpret_cast<CollateExpr *>(pg_expr);
		auto inner = BindExpression(reinterpret_cast<::Node *>(collate->arg));
		if (!inner)
			return nullptr;
		const LogicalType dst = TypeBinder::BindType(
			static_cast<uint32_t>(exprType(pg_expr)),
			exprTypmod(pg_expr),
			static_cast<uint32_t>(collate->collOid),
			type_registry_).logical_type;
		if (inner->return_type.id == dst.id &&
			inner->return_type.physical_type == dst.physical_type)
		{
			inner->return_type = dst;
			if (inner->type == yaap::ExpressionType::BOUND_CONSTANT)
				static_cast<yaap::BoundConstantExpression *>(inner.get())->val.SetType(dst);
		}
		return inner;
	}

	if (IsA(pg_expr, CoalesceExpr))
	{
		CoalesceExpr *coalesce_expr = reinterpret_cast<CoalesceExpr *>(pg_expr);
		const int32 coal_typmod = exprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(coalesce_expr->coalescetype),
			coal_typmod,
			static_cast<uint32_t>(coalesce_expr->coalescecollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> raw_children;
		std::vector<const yaap::Expression *> branch_ptrs;
		ListCell *lc;
		foreach(lc, coalesce_expr->args)
		{
			auto arg = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!arg)
				throw yaap::UnsupportedQueryException("Failed to bind CoalesceExpr argument");
			branch_ptrs.push_back(arg.get());
			raw_children.push_back(std::move(arg));
		}
		if (coal_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);

		std::vector<LogicalTypeId> arg_ids;
		std::vector<std::unique_ptr<yaap::Expression>> children;
		arg_ids.reserve(raw_children.size());
		std::vector<LogicalType> arg_lts;
		arg_lts.reserve(raw_children.size());
		children.reserve(raw_children.size());
		for (auto &arg : raw_children)
		{
			arg = CastOrAdoptType(std::move(arg), ret_lt, type_registry_);
			arg_lts.push_back(arg->return_type);
			children.push_back(std::move(arg));
		}
		auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCoalesce, "coalesce", std::move(arg_lts), ret_lt);
		auto fn = std::make_unique<yaap::BoundFunctionExpression>("coalesce", std::move(bf), ret_lt);
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, CaseTestExpr))
	{
		if (!case_test_arg_stack_.empty() && case_test_arg_stack_.back() != nullptr)
			return BindExpression(case_test_arg_stack_.back());
		throw yaap::UnsupportedQueryException("Unsupported CaseTestExpr outside CaseExpr context");
	}

	if (IsA(pg_expr, CaseExpr))
	{
		CaseExpr *case_expr = reinterpret_cast<CaseExpr *>(pg_expr);
		const int32 case_typmod = exprTypmod(pg_expr);
		LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(case_expr->casetype),
			case_typmod,
			static_cast<uint32_t>(case_expr->casecollid),
			type_registry_).logical_type;

		struct CaseArgGuard {
			std::vector<::Node *> &stack;
			bool pushed = false;
			CaseArgGuard(std::vector<::Node *> &s, ::Node *arg) : stack(s)
			{
				if (arg != nullptr)
				{
					stack.push_back(arg);
					pushed = true;
				}
			}
			~CaseArgGuard()
			{
				if (pushed)
					stack.pop_back();
			}
		} guard(case_test_arg_stack_, reinterpret_cast<::Node *>(case_expr->arg));

		struct RawWhen {
			std::unique_ptr<yaap::Expression> cond;
			std::unique_ptr<yaap::Expression> res;
		};
		std::vector<RawWhen> raw_whens;
		std::vector<const yaap::Expression *> branch_ptrs;
		ListCell *lc;
		foreach(lc, case_expr->args)
		{
			CaseWhen *when = static_cast<CaseWhen *>(lfirst(lc));
			auto cond_expr = BindExpression(reinterpret_cast<::Node *>(when->expr));
			auto res_expr = BindExpression(reinterpret_cast<::Node *>(when->result));
			if (!cond_expr || !res_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr branch");
			branch_ptrs.push_back(res_expr.get());
			raw_whens.push_back(RawWhen{std::move(cond_expr), std::move(res_expr)});
		}
		std::unique_ptr<yaap::Expression> else_expr;
		if (case_expr->defresult != nullptr)
		{
			else_expr = BindExpression(reinterpret_cast<::Node *>(case_expr->defresult));
			if (!else_expr)
				throw yaap::UnsupportedQueryException("Failed to bind CaseExpr default branch");
			branch_ptrs.push_back(else_expr.get());
		}

		if (case_typmod < VARHDRSZ)
			ret_lt = ReconcileUntypedDecimalBranches(ret_lt, branch_ptrs);

		auto out = std::make_unique<yaap::BoundCaseExpression>(ret_lt);
		out->case_checks.reserve(raw_whens.size());
		for (auto &w : raw_whens)
		{
			auto res = CastOrAdoptType(std::move(w.res), ret_lt, type_registry_);
			out->case_checks.push_back(yaap::CaseCheck{std::move(w.cond), std::move(res)});
		}
		if (else_expr != nullptr)
			out->else_expr = CastOrAdoptType(std::move(else_expr), ret_lt, type_registry_);
		return out;
	}

	if (IsA(pg_expr, Aggref))
	{
		Aggref *agg = reinterpret_cast<Aggref *>(pg_expr);
		if (agg->aggorder != nullptr || agg->aggfilter != nullptr ||
			agg->aggvariadic || agg->aggsplit != AGGSPLIT_SIMPLE)
			throw yaap::UnsupportedQueryException("Unsupported query shape: complex Aggref (ORDER BY / FILTER / VARIADIC / split)");

		const std::string fname = LookupProcNameStr(agg->aggfnoid);
		const LogicalType ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(agg->aggtype),
			-1,
			static_cast<uint32_t>(agg->aggcollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> children;
		std::vector<LogicalType> arg_types;
		ListCell *lc;
		foreach(lc, agg->args)
		{
			TargetEntry *arg_te = static_cast<TargetEntry *>(lfirst(lc));
			if (arg_te->resjunk)
				continue;
			auto ch = BindExpression(reinterpret_cast<::Node *>(arg_te->expr));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind Aggref argument");
			arg_types.push_back(ch->return_type);
			children.push_back(std::move(ch));
		}

		bool found_agg = false;
		yaap::core::BoundAggregateFunction bound_agg =
			yaap::core::AggregateRegistry::Instance().Resolve(
				fname, arg_types, agg->aggstar, ret_lt, &found_agg);
		if (!found_agg || !bound_agg.IsValid())
			throw yaap::UnsupportedQueryException("Unsupported aggregate function: " + fname);

		auto aggregate = std::make_unique<yaap::BoundAggregateExpression>(
			fname, std::move(bound_agg), agg->aggdistinct != nullptr, ret_lt);
		aggregate->children = std::move(children);

		if (aggregate->return_type.id == LogicalTypeId::DECIMAL &&
			!aggregate->children.empty() && aggregate->children[0] != nullptr)
		{
			const LogicalType ct = aggregate->children[0]->return_type;
			const int8_t in_scale = (ct.id == LogicalTypeId::DECIMAL) ? ct.scale : int8_t{0};
			if (aggregate->bound_agg.IsSum())
			{
				aggregate->return_type = LogicalType::Decimal(38, in_scale);
			}
			else if (aggregate->bound_agg.IsAvg() || aggregate->bound_agg.IsStddevSamp())
			{
				aggregate->return_type = LogicalType::Decimal(
					38, static_cast<int8_t>(std::min<int>(18, static_cast<int>(in_scale) + 4)));
			}
			else if ((aggregate->bound_agg.IsMin() || aggregate->bound_agg.IsMax()) &&
					 ct.id == LogicalTypeId::DECIMAL)
			{
				aggregate->return_type = LogicalType::Decimal(
					(ct.precision > 18 || ct.scale > 6) ? 38 : 18, ct.scale);
			}
			aggregate->bound_agg.return_type = aggregate->return_type;
		}
		return aggregate;
	}

	if (IsA(pg_expr, WindowFunc))
	{
		WindowFunc *window = reinterpret_cast<WindowFunc *>(pg_expr);
		const std::string fname = LookupProcNameStr(window->winfnoid);
		const yaap::WindowFunctionKind kind = FunctionBinder::ClassifyWindow(fname);
		if (!IsExecutorSupportedWindowKind(kind))
			throw yaap::UnsupportedQueryException("Unsupported window function: " + fname);
		/*
		 * The window operator has no notion of a FILTER clause: binding the
		 * call anyway computed the aggregate over every row of the frame
		 * (sum(x) FILTER (WHERE ok) OVER () returned the unfiltered sum).
		 */
		if (window->aggfilter != nullptr)
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: window function with FILTER clause: " + fname);

		const LogicalType base_ret_lt = TypeBinder::BindType(
			static_cast<uint32_t>(window->wintype),
			-1,
			static_cast<uint32_t>(window->wincollid),
			type_registry_).logical_type;

		std::vector<std::unique_ptr<yaap::Expression>> children;
		ListCell *lc;
		foreach(lc, window->args)
		{
			auto ch = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!ch)
				throw yaap::UnsupportedQueryException("Failed to bind WindowFunc argument");
			children.push_back(std::move(ch));
		}

		const LogicalType ret_lt = ComputeWindowReturnType(kind, base_ret_lt, children);

		BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kCopySlot, fname, {}, ret_lt);

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(placeholder), ret_lt);
		fn->winref = window->winref;
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, SubLink))
	{
		SubLink *sublink = reinterpret_cast<SubLink *>(pg_expr);
		if (sublink->subLinkType == ARRAY_SUBLINK || sublink->subLinkType == CTE_SUBLINK)
			throw yaap::UnsupportedQueryException(
				"Unsupported SubLink type: " + SubLinkName(static_cast<int>(sublink->subLinkType)));
		LogicalType sublink_lt = LogicalType::Boolean();
		if (sublink->subLinkType == EXPR_SUBLINK || sublink->subLinkType == ROWCOMPARE_SUBLINK ||
			sublink->subLinkType == MULTIEXPR_SUBLINK)
		{
			sublink_lt = TypeBinder::BindType(
				static_cast<uint32_t>(exprType(pg_expr)),
				exprTypmod(pg_expr),
				static_cast<uint32_t>(exprCollation(pg_expr)),
				type_registry_).logical_type;
		}
		auto subquery_expr = std::make_unique<yaap::BoundSubqueryExpression>(
			static_cast<int>(sublink->subLinkType),
			SubLinkName(static_cast<int>(sublink->subLinkType)));
		subquery_expr->return_type = sublink_lt;

		if (sublink->subselect != nullptr && IsA(sublink->subselect, Query))
		{
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			child.cte_scopes_ = cte_scopes_;
			auto plan = child.BindQuery(reinterpret_cast<::Query *>(sublink->subselect));
			if (!plan)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink subquery");
			next_table_index_ = child.next_table_index_;
			subquery_expr->subquery_plan = std::move(plan);
		}
		if (sublink->testexpr != nullptr)
		{
			auto testexpr = BindExpression(sublink->testexpr);
			if (!testexpr)
				throw yaap::UnsupportedQueryException("Failed to bind SubLink test expression");
			subquery_expr->children.push_back(std::move(testexpr));
		}
		return subquery_expr;
	}

	if (IsA(pg_expr, GroupingFunc))
	{
		GroupingFunc *gf = reinterpret_cast<GroupingFunc *>(pg_expr);
		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"__grouping_func", BoundFunction{}, LogicalType::Integer());
		ListCell *lc;
		foreach(lc, gf->refs)
			fn->children.push_back(MakeTypedInt32Const(lfirst_int(lc)));
		return fn;
	}

	if (IsA(pg_expr, Const))
		return BindConstNode(reinterpret_cast<const ::Const *>(pg_expr));

	if (IsA(pg_expr, Param))
	{
		Param *param = reinterpret_cast<Param *>(pg_expr);
		if (param->paramkind != PARAM_SUBLINK)
			throw yaap::UnsupportedQueryException("Unsupported query shape: external/exec Param");
		const LogicalType plt = TypeBinder::BindType(
			static_cast<uint32_t>(param->paramtype),
			param->paramtypmod,
			static_cast<uint32_t>(param->paramcollid),
			type_registry_).logical_type;
		return std::make_unique<yaap::BoundConstantExpression>(
			"param$" + std::to_string(param->paramid), false, plt);
	}

	if (IsA(pg_expr, Integer))
		return MakeTypedInt32Const(static_cast<int32_t>(intVal(pg_expr)));

	if (IsA(pg_expr, Boolean))
		return MakeTypedBoolConst(boolVal(pg_expr));

	throw yaap::UnsupportedQueryException(
		std::string("Unsupported expression node tag: ") + std::to_string(nodeTag(pg_expr)));
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindFromExprList(::List *fromlist)
{
	if (fromlist == nullptr || list_length(fromlist) == 0)
		return nullptr;

	ListCell *lc;
	std::unique_ptr<yaap::LogicalOperator> left_child;
	foreach(lc, fromlist)
	{
		auto child = BindFromNode(static_cast<::Node *>(lfirst(lc)));
		if (!child)
			return nullptr;
		if (!left_child)
		{
			left_child = std::move(child);
		}
		else
		{
			auto cp = std::make_unique<yaap::LogicalCrossProduct>();
			cp->children.push_back(std::move(left_child));
			cp->children.push_back(std::move(child));
			PropagateCrossProductCardinality(*cp);
			left_child = std::move(cp);
		}
	}
	return left_child;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindFromNode(::Node *pg_node)
{
	if (!pg_node)
		return nullptr;

	if (IsA(pg_node, RangeTblRef))
	{
		RangeTblRef *rtref = reinterpret_cast<RangeTblRef *>(pg_node);
		RangeTblEntry *rte = GetRte(rtref->rtindex);

		if (rte->rtekind == RTE_RELATION)
		{
			struct RelationCloseGuard {
				Relation rel = nullptr;
				~RelationCloseGuard()
				{
					if (rel != nullptr)
						relation_close(rel, NoLock);
				}
			};
			if (!OidIsValid(rte->relid))
				throw yaap::UnsupportedQueryException("Unsupported relation RTE without valid relid");

			RelationCloseGuard rel_guard{relation_open(rte->relid, NoLock)};
			Relation rel = rel_guard.rel;
			if (rel == nullptr || rel->rd_rel == nullptr)
				throw yaap::UnsupportedQueryException("Failed to open scanned relation");
			if (rel->rd_rel->relkind != RELKIND_RELATION && rel->rd_rel->relkind != RELKIND_MATVIEW)
				throw yaap::UnsupportedQueryException("Unsupported relation kind (requires table or materialized view)");
			if (rel->rd_rel->relkind == RELKIND_MATVIEW && !RelationIsPopulated(rel))
				throw yaap::UnsupportedQueryException("Materialized view has not been populated");
			if (rel->rd_rel->relpersistence == RELPERSISTENCE_TEMP)
				throw yaap::UnsupportedQueryException("Temporary tables cannot be scanned by parallel workers");
			if (rel->rd_rel->relam != HEAP_TABLE_AM_OID)
				throw yaap::UnsupportedQueryException("Unsupported table access method (requires heap)");
			/* PG sets rte->inh=true on ordinary tables too; only reject when subclasses/partitions exist. */
			if (rte->inh && rel->rd_rel->relhassubclass)
				throw yaap::UnsupportedQueryException("Unsupported inherited or partitioned parent relation");
			RecordReferencedRelid(static_cast<uint32_t>(rte->relid));

			/*
			 * VIRTUAL generated columns are not stored in the heap.  PostgreSQL's
			 * planner substitutes the generation expression for every reference
			 * (expand_virtual_generated_columns), but that runs inside
			 * standard_planner, i.e. after this hook received the parse tree.  A
			 * scan here would read the column's NULL placeholder instead of its
			 * value, so reject the shape before registration and let PostgreSQL
			 * run the query.
			 */
			if (rel->rd_att != nullptr && rel->rd_att->constr != nullptr &&
				rel->rd_att->constr->has_generated_virtual)
			{
				const RTEPermissionInfo *perminfo = nullptr;
				if (rte->perminfoindex > 0 && rteperminfos_ != nullptr &&
					rte->perminfoindex <= list_length(rteperminfos_))
					perminfo = static_cast<const RTEPermissionInfo *>(
						list_nth(rteperminfos_, rte->perminfoindex - 1));
				TupleDesc tupdesc = RelationGetDescr(rel);
				for (int attno = 1; attno <= tupdesc->natts; ++attno)
				{
					Form_pg_attribute attr = TupleDescAttr(tupdesc, attno - 1);
					/* selectedCols stores attno offset by
					 * FirstLowInvalidHeapAttributeNumber.  Without the permission
					 * info, be conservative and reject the scan. */
					if (!attr->attisdropped &&
						attr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL &&
						(perminfo == nullptr ||
						 bms_is_member(attno - FirstLowInvalidHeapAttributeNumber, perminfo->selectedCols)))
						throw yaap::UnsupportedQueryException(
							std::string("Unsupported query shape: virtual generated column \"") +
							NameStr(attr->attname) + "\" is referenced");
				}
			}

			yaap::TableIndex table_index = GenerateTableIndex();
			auto get = std::make_unique<yaap::LogicalGet>(
				table_index,
				rtref->rtindex,
				static_cast<unsigned int>(rte->relid),
				GetRteName(rtref->rtindex));

			if (rte->eref && rte->eref->colnames)
			{
				const size_t column_count = list_length(rte->eref->colnames);
				get->output_names.reserve(column_count);
				get->output_types.reserve(column_count);
				TupleDesc tupdesc = RelationGetDescr(rel);
				for (size_t idx = 0; idx < column_count; ++idx)
				{
					Node *cname = static_cast<Node *>(list_nth(rte->eref->colnames, static_cast<int>(idx)));
					get->output_names.push_back(cname ? strVal(cname) : "col" + std::to_string(idx + 1));
					yaap::ColumnTypeInfo type_info{};
					if (tupdesc != nullptr && idx < static_cast<size_t>(tupdesc->natts))
					{
						Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(idx));
						if (!attr->attisdropped)
						{
							TypeBindResult res;
							if (TypeBinder::TryBindType(
									static_cast<uint32_t>(attr->atttypid),
									attr->atttypmod,
									static_cast<uint32_t>(attr->attcollation),
									type_registry_,
									res))
								type_info.logical_type = res.logical_type;
						}
					}
					get->output_types.push_back(type_info);
				}
			}
			get->estimated_cardinality = EstimateBaseCardinality(rte);
			RegisterOutputBindings(rtref->rtindex, rte, get.get());
			return get;
		}

		if (rte->rtekind == RTE_SUBQUERY)
		{
			if (!rte->subquery || !IsA(rte->subquery, Query))
				throw yaap::UnsupportedQueryException("Unsupported subquery RTE");
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			child.cte_scopes_ = cte_scopes_;
			auto subquery = child.BindQuery(reinterpret_cast<::Query *>(rte->subquery));
			if (!subquery)
				throw yaap::UnsupportedQueryException("Failed to bind subquery RTE");
			next_table_index_ = child.next_table_index_;
			RegisterOutputBindings(rtref->rtindex, rte, subquery.get());
			return subquery;
		}

		if (rte->rtekind == RTE_CTE)
		{
			if (rte->self_reference)
				throw yaap::UnsupportedQueryException("Unsupported recursive CTE");
			CommonTableExpr *cte = nullptr;
			size_t found_scope_idx = cte_scopes_.size();
			if (!cte_scopes_.empty() && rte->ctelevelsup < cte_scopes_.size())
			{
				const size_t target_idx = cte_scopes_.size() - 1 - rte->ctelevelsup;
				for (auto *entry : cte_scopes_[target_idx])
				{
					if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0)
					{
						cte = entry;
						found_scope_idx = target_idx;
						break;
					}
				}
			}
			if (!cte)
			{
				for (size_t s = cte_scopes_.size(); s-- > 0;)
				{
					for (auto *entry : cte_scopes_[s])
					{
						if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0)
						{
							cte = entry;
							found_scope_idx = s;
							break;
						}
					}
					if (cte)
						break;
				}
			}
			if (!cte || !cte->ctequery || !IsA(cte->ctequery, Query))
				throw yaap::UnsupportedQueryException("Unsupported CTE RTE");
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			if (found_scope_idx < cte_scopes_.size())
				child.cte_scopes_.assign(cte_scopes_.begin(), cte_scopes_.begin() + found_scope_idx + 1);
			else
				child.cte_scopes_ = cte_scopes_;
			auto cte_plan = child.BindQuery(reinterpret_cast<::Query *>(cte->ctequery));
			if (!cte_plan)
				throw yaap::UnsupportedQueryException("Failed to bind CTE RTE");
			next_table_index_ = child.next_table_index_;
			RegisterOutputBindings(rtref->rtindex, rte, cte_plan.get());
			return cte_plan;
		}

		throw yaap::UnsupportedQueryException("Unsupported range table entry kind");
	}

	if (IsA(pg_node, JoinExpr))
	{
		JoinExpr *jexpr = reinterpret_cast<JoinExpr *>(pg_node);
		auto left_child = BindFromNode(jexpr->larg);
		auto right_child = BindFromNode(jexpr->rarg);
		if (!left_child || !right_child)
			throw yaap::UnsupportedQueryException("Failed to bind JoinExpr children");

		auto join_op = std::make_unique<yaap::LogicalComparisonJoin>(MapPGJoinType(jexpr->jointype));
		join_op->children.push_back(std::move(left_child));
		join_op->children.push_back(std::move(right_child));
		if (join_op->children[0]->estimated_cardinality != 0 &&
			join_op->children[1]->estimated_cardinality != 0)
			join_op->estimated_cardinality =
				join_op->children[0]->estimated_cardinality * join_op->children[1]->estimated_cardinality;

		if (jexpr->quals != nullptr)
		{
			auto join_cond = BindExpression(jexpr->quals);
			if (!join_cond)
				throw yaap::UnsupportedQueryException("Failed to bind JoinExpr quals");
			join_op->conditions.push_back(std::move(join_cond));
		}
		return join_op;
	}

	throw yaap::UnsupportedQueryException(
		std::string("Unsupported FROM node type: ") + std::to_string(nodeTag(pg_node)));
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindSetOperation(::Query *pg_query, ::Node *setop_node)
{
	if (!setop_node)
		throw yaap::UnsupportedQueryException("Set operation missing setOperations tree");
	if (IsA(setop_node, RangeTblRef))
		return BindFromNode(setop_node);
	if (!IsA(setop_node, SetOperationStmt))
		throw yaap::UnsupportedQueryException("Unsupported set operation node type");

	auto *setop_stmt = reinterpret_cast<SetOperationStmt *>(setop_node);
	if (setop_stmt->op != SETOP_UNION &&
		setop_stmt->op != SETOP_INTERSECT &&
		setop_stmt->op != SETOP_EXCEPT)
		throw yaap::UnsupportedQueryException("Unsupported query shape: set operation type");
	if ((setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT) && setop_stmt->all)
		throw yaap::UnsupportedQueryException("Unsupported query shape: INTERSECT ALL / EXCEPT ALL");

	auto left = BindSetOperation(pg_query, setop_stmt->larg);
	auto right = BindSetOperation(pg_query, setop_stmt->rarg);
	if (!left || !right)
		throw yaap::UnsupportedQueryException("Failed to bind set operation children");

	auto left_outputs = CollectProducedOutputs(left.get());
	auto right_outputs = CollectProducedOutputs(right.get());
	if (left_outputs.empty() || right_outputs.empty() || left_outputs.size() != right_outputs.size())
		throw yaap::UnsupportedQueryException("Set operation children must expose equal width");

	if (setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT)
	{
		auto join_op = std::make_unique<yaap::LogicalComparisonJoin>(
			setop_stmt->op == SETOP_INTERSECT ? yaap::JOIN_SEMI : yaap::JOIN_ANTI);
		join_op->null_keys_match = true;
		for (size_t idx = 0; idx < left_outputs.size(); ++idx)
		{
			auto lref = std::make_unique<yaap::BoundColumnRefExpression>(
				left_outputs[idx].binding, "setop_l", left_outputs[idx].name, left_outputs[idx].logical_type);
			auto rref = std::make_unique<yaap::BoundColumnRefExpression>(
				right_outputs[idx].binding, "setop_r", right_outputs[idx].name, right_outputs[idx].logical_type);
			auto eq = yaap::MakeBoundComparison("=", std::move(lref), std::move(rref));
			if (!eq->bound_fn.IsValid() && left_outputs[idx].logical_type.SupportsByteHashEq())
			{
				eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCmpBytesEqNe,
					"=",
					{left_outputs[idx].logical_type, right_outputs[idx].logical_type},
					LogicalType::Boolean(),
					core::KernelBindData::Cmp(CmpKind::EQ));
			}
			if (!eq->bound_fn.IsValid())
				throw yaap::UnsupportedQueryException("Unsupported INTERSECT/EXCEPT column type");
			join_op->conditions.push_back(std::move(eq));
		}
		join_op->children.push_back(std::move(left));
		join_op->children.push_back(std::move(right));
		join_op->estimated_cardinality = join_op->children[0]->estimated_cardinality;

		auto distinct = std::make_unique<yaap::LogicalDistinct>();
		for (size_t idx = 0; idx < left_outputs.size(); ++idx)
		{
			distinct->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				left_outputs[idx].binding, "setop_l", left_outputs[idx].name, left_outputs[idx].logical_type));
		}
		distinct->children.push_back(std::move(join_op));
		PropagateUnaryCardinality(*distinct);
		return distinct;
	}

	auto setop = std::make_unique<yaap::LogicalSetOperation>(
		GenerateTableIndex(), yaap::SetOperationType::UNION, true);
	setop->output_names.reserve(left_outputs.size());
	for (const auto &output : left_outputs)
		setop->output_names.push_back(output.name);
	setop->children.push_back(std::move(left));
	setop->children.push_back(std::move(right));
	setop->estimated_cardinality =
		setop->children[0]->estimated_cardinality + setop->children[1]->estimated_cardinality;

	if (!setop_stmt->all)
	{
		auto distinct = std::make_unique<yaap::LogicalDistinct>();
		for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
		{
			distinct->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
				"setop",
				setop->output_names[idx],
				left_outputs[idx].logical_type));
		}
		distinct->children.push_back(std::move(setop));
		PropagateUnaryCardinality(*distinct);
		return distinct;
	}
	return setop;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindAggregate(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	/*
	 * SQL semantics: a HAVING clause without GROUP BY is one implicit group even
	 * when the query has no aggregate function.  PostgreSQL never looks at the
	 * table for it: the HAVING is a one-time filter over a single dummy row, so
	 * the WHERE clause is not evaluated either (SELECT 1 FROM t WHERE 1/a = 1
	 * HAVING true returns one row).  pg_yaap has no such dummy input: binding
	 * the shape as an aggregate over the scan would evaluate the WHERE (and
	 * raise where PostgreSQL does not), and dropping the aggregate node applied
	 * the HAVING once per input row.  It stays on PostgreSQL.
	 */
	if (!pg_query->hasAggs && pg_query->groupClause == nullptr && pg_query->groupingSets == nullptr)
	{
		if (pg_query->havingQual != nullptr)
			throw yaap::UnsupportedQueryException(
				"Unsupported query shape: HAVING without aggregates or GROUP BY");
		return input;
	}

	auto gsets = ExpandQueryGroupingSets(pg_query);
	auto raw_gfuncs = CollectQueryGroupingFuncs(pg_query);
	bool use_grouping_sets_expansion = false;
	if (pg_query->groupingSets != nullptr && !gsets.empty())
	{
		if (gsets.size() > 1 || !raw_gfuncs.empty())
		{
			use_grouping_sets_expansion = true;
		}
		else
		{
			ListCell *lc;
			foreach(lc, pg_query->groupClause)
			{
				auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
				if (gsets[0].find(sgc->tleSortGroupRef) == gsets[0].end())
				{
					use_grouping_sets_expansion = true;
					break;
				}
			}
		}
	}

	if (use_grouping_sets_expansion)
	{
		std::vector<Index> group_refs;
		std::vector<std::unique_ptr<yaap::Expression>> group_exprs;
		std::vector<std::string> raw_group_keys;
		std::vector<std::string> group_names;
		std::vector<LogicalType> group_types;

		ListCell *lc;
		foreach(lc, pg_query->groupClause)
		{
			SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Group reference not found in targetList");
			auto group_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
			PromoteScalarSubqueryExpression(group_expr, input, *this);
			group_refs.push_back(sgc->tleSortGroupRef);
			group_names.push_back(
				tle->resname ? tle->resname : DerivedColumnName(group_expr.get(), group_names.size()));
			raw_group_keys.push_back(raw_group_key);
			group_types.push_back(group_expr->return_type);
			group_exprs.push_back(std::move(group_expr));
		}

		auto aggrefs = CollectQueryAggregates(pg_query);
		std::set<std::string> aggregate_fingerprints;
		std::vector<std::unique_ptr<yaap::Expression>> agg_exprs;
		std::vector<std::string> raw_agg_keys;
		std::vector<std::string> agg_names;
		for (auto *aggref : aggrefs)
		{
			auto aggregate_expr = BindExpression(reinterpret_cast<::Node *>(aggref));
			const std::string raw_fp = ExpressionSemanticKey(aggregate_expr.get());
			if (!aggregate_fingerprints.insert(raw_fp).second)
				continue;
			PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
			agg_names.push_back(DerivedColumnName(aggregate_expr.get(), agg_names.size()));
			raw_agg_keys.push_back(raw_fp);
			agg_exprs.push_back(std::move(aggregate_expr));
		}

		struct UniqueGroupingFunc {
			std::vector<Index> refs;
			std::string raw_key;
			std::string name;
		};
		std::vector<UniqueGroupingFunc> unique_gfuncs;
		std::set<std::string> gfunc_seen;
		for (auto *gf : raw_gfuncs)
		{
			auto gf_expr = BindExpression(reinterpret_cast<::Node *>(gf));
			const std::string raw_key = ExpressionSemanticKey(gf_expr.get());
			if (!gfunc_seen.insert(raw_key).second)
				continue;
			UniqueGroupingFunc entry;
			entry.raw_key = raw_key;
			entry.name = "grouping_" + std::to_string(unique_gfuncs.size() + 1);
			ListCell *rlc;
			foreach(rlc, gf->refs)
				entry.refs.push_back(static_cast<Index>(lfirst_int(rlc)));
			unique_gfuncs.push_back(std::move(entry));
		}

		auto can_chain_rollup = [&]() -> bool {
			if (gsets.size() < 2)
				return false;
			for (const auto &ae : agg_exprs)
			{
				if (!ae || ae->type != yaap::ExpressionType::BOUND_AGGREGATE)
					return false;
				const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(ae.get());
				if (agg->is_distinct || agg->children.size() != 1)
					return false;
				if (!agg->bound_agg.IsSum() &&
					!agg->bound_agg.IsMin() &&
					!agg->bound_agg.IsMax() &&
					!agg->bound_agg.IsAvg())
					return false;
			}
			std::vector<size_t> ord(gsets.size());
			for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
			std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
				return gsets[a].size() > gsets[b].size();
			});
			for (size_t k = 1; k < ord.size(); ++k)
			{
				for (Index r : gsets[ord[k]])
				{
					if (gsets[ord[k - 1]].find(r) == gsets[ord[k - 1]].end())
						return false;
				}
			}
			return true;
		};

		std::vector<std::string> unified_names;
		std::vector<std::string> unified_keys;
		for (size_t g = 0; g < group_exprs.size(); ++g)
		{
			unified_names.push_back(group_names[g]);
			unified_keys.push_back(raw_group_keys[g]);
		}
		for (size_t a = 0; a < agg_exprs.size(); ++a)
		{
			unified_names.push_back(agg_names[a]);
			unified_keys.push_back(raw_agg_keys[a]);
		}
		for (size_t f = 0; f < unique_gfuncs.size(); ++f)
		{
			unified_names.push_back(unique_gfuncs[f].name);
			unified_keys.push_back(unique_gfuncs[f].raw_key);
		}

		if (can_chain_rollup())
		{
			std::vector<size_t> ord(gsets.size());
			for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
			std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
				return gsets[a].size() > gsets[b].size();
			});

			struct RollupAggPlan {
				std::string combine_fn;
				yaap::core::BoundAggregateFunction combine_agg{};
				LogicalType sum_type = LogicalType::Invalid();
				LogicalType final_type = LogicalType::Invalid();
				bool is_avg = false;
				size_t sum_idx = 0;
				size_t cnt_idx = 0;
			};
			std::vector<RollupAggPlan> agg_plans(agg_exprs.size());
			size_t n_partial_aggs = 0;
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(agg_exprs[a].get());
				agg_plans[a].final_type = agg->return_type;
				if (agg->bound_agg.IsAvg())
				{
					agg_plans[a].combine_fn = "sum";
					agg_plans[a].is_avg = true;
					const LogicalType &arg_lt = agg->children[0]->return_type;
					if (arg_lt.id == LogicalTypeId::DECIMAL)
						agg_plans[a].sum_type = LogicalType::Decimal(38, arg_lt.scale);
					else if (arg_lt.id == LogicalTypeId::BIGINT)
						agg_plans[a].sum_type = LogicalType::Decimal(38, 0);
					else if (arg_lt.IsIntegral())
						agg_plans[a].sum_type = LogicalType::Bigint();
					else
						agg_plans[a].sum_type = LogicalType::Double();
					agg_plans[a].combine_agg = yaap::core::AggregateRegistry::Instance().Resolve(
						"sum", {agg_plans[a].sum_type}, false, agg_plans[a].sum_type);
					agg_plans[a].sum_idx = n_partial_aggs++;
					agg_plans[a].cnt_idx = n_partial_aggs++;
				}
				else
				{
					agg_plans[a].combine_fn = agg->function_name;
					agg_plans[a].combine_agg = agg->bound_agg;
					agg_plans[a].sum_type = agg->return_type;
					agg_plans[a].sum_idx = n_partial_aggs++;
				}
			}

			const size_t n_levels = ord.size();
			std::vector<std::unique_ptr<yaap::LogicalMaterializedCTE>> ctes;
			ctes.reserve(n_levels - 1);
			std::vector<yaap::TableIndex> cte_tis(n_levels - 1);
			std::vector<std::string> cte_names(n_levels - 1);
			std::vector<std::vector<std::string>> cte_out_names(n_levels - 1);
			std::vector<std::vector<yaap::ColumnTypeInfo>> cte_out_types(n_levels - 1);
			std::vector<size_t> cte_cards(n_levels - 1, 1);
			std::vector<std::vector<ssize_t>> level_group_pos(
				n_levels, std::vector<ssize_t>(group_exprs.size(), -1));
			std::vector<size_t> level_ngroups(n_levels, 0);
			std::unique_ptr<yaap::LogicalAggregate> last_agg;

			std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> empty_bmap;
			for (size_t lvl = 0; lvl < n_levels; ++lvl)
			{
				const auto &gset = gsets[ord[lvl]];
				auto agg_l = std::make_unique<yaap::LogicalAggregate>(
					GenerateTableIndex(), GenerateTableIndex());

				if (lvl == 0)
				{
					for (size_t g = 0; g < group_exprs.size(); ++g)
					{
						if (gset.find(group_refs[g]) != gset.end())
						{
							level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
							agg_l->groups.push_back(std::move(group_exprs[g]));
							agg_l->raw_group_keys.push_back(raw_group_keys[g]);
							agg_l->group_names.push_back(group_names[g]);
						}
					}
					for (size_t a = 0; a < agg_exprs.size(); ++a)
					{
						auto *orig = static_cast<yaap::BoundAggregateExpression *>(agg_exprs[a].get());
						if (agg_plans[a].is_avg)
						{
							auto partial_sum_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"sum", {orig->children[0]->return_type}, false, agg_plans[a].sum_type);
							auto partial_cnt_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"count", {orig->children[0]->return_type}, false, LogicalType::Bigint());
							auto sum_expr = std::make_unique<yaap::BoundAggregateExpression>(
								"sum", std::move(partial_sum_agg), false, agg_plans[a].sum_type);
							auto cnt_expr = std::make_unique<yaap::BoundAggregateExpression>(
								"count", std::move(partial_cnt_agg), false, LogicalType::Bigint());
							cnt_expr->children.push_back(CloneExprWithBindingMap(orig->children[0].get(), empty_bmap));
							sum_expr->children.push_back(std::move(orig->children[0]));
							agg_l->expressions.push_back(std::move(sum_expr));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__sum");
							agg_l->aggregate_names.push_back(agg_names[a] + "__sum");
							agg_l->expressions.push_back(std::move(cnt_expr));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
							agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
						}
						else
						{
							agg_l->expressions.push_back(std::move(agg_exprs[a]));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a]);
							agg_l->aggregate_names.push_back(agg_names[a]);
						}
					}
					agg_l->children.push_back(std::move(input));
					if (agg_l->groups.empty())
						agg_l->estimated_cardinality = 1;
					else
						PropagateUnaryCardinality(*agg_l);
				}
				else
				{
					const size_t prev = lvl - 1;
					yaap::TableIndex scan_ti = GenerateTableIndex();
					auto prev_ref = std::make_unique<yaap::LogicalCTERef>(
						scan_ti, cte_tis[prev], cte_names[prev]);
					prev_ref->output_names = cte_out_names[prev];
					prev_ref->output_types = cte_out_types[prev];
					prev_ref->estimated_cardinality = cte_cards[prev];

					for (size_t g = 0; g < group_exprs.size(); ++g)
					{
						if (gset.find(group_refs[g]) != gset.end())
						{
							const size_t prev_col = static_cast<size_t>(level_group_pos[prev][g]);
							level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
							agg_l->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_col}},
								"rollup", group_names[g], group_types[g]));
							agg_l->raw_group_keys.push_back(raw_group_keys[g]);
							agg_l->group_names.push_back(group_names[g]);
						}
					}
					const size_t prev_agg_base = level_ngroups[prev];
					for (size_t a = 0; a < agg_exprs.size(); ++a)
					{
						const auto &plan = agg_plans[a];
						auto comb = std::make_unique<yaap::BoundAggregateExpression>(
							plan.combine_fn, plan.combine_agg, false, plan.sum_type);
						comb->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_agg_base + plan.sum_idx}},
							"rollup",
							plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a],
							plan.sum_type));
						agg_l->expressions.push_back(std::move(comb));
						agg_l->raw_aggregate_keys.push_back(
							plan.is_avg ? (raw_agg_keys[a] + "__sum") : raw_agg_keys[a]);
						agg_l->aggregate_names.push_back(
							plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a]);
						if (plan.is_avg)
						{
							auto cnt_comb_agg = yaap::core::AggregateRegistry::Instance().Resolve(
								"sum", {LogicalType::Bigint()}, false, LogicalType::Bigint());
							auto cnt_comb = std::make_unique<yaap::BoundAggregateExpression>(
								"sum", std::move(cnt_comb_agg), false, LogicalType::Bigint());
							cnt_comb->children.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{prev_agg_base + plan.cnt_idx}},
								"rollup",
								agg_names[a] + "__cnt",
								LogicalType::Bigint()));
							agg_l->expressions.push_back(std::move(cnt_comb));
							agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
							agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
						}
					}
					agg_l->children.push_back(std::move(prev_ref));
					agg_l->estimated_cardinality = agg_l->groups.empty()
						? 1 : std::max<size_t>(1, cte_cards[prev] / 4);
				}

				level_ngroups[lvl] = agg_l->groups.size();
				if (lvl + 1 < n_levels)
				{
					auto mat_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
					std::vector<yaap::ColumnTypeInfo> out_types;
					for (size_t k = 0; k < agg_l->groups.size(); ++k)
					{
						const LogicalType gt = agg_l->groups[k]->return_type;
						mat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_l->group_index, yaap::ProjectionIndex{k}},
							"group", agg_l->group_names[k], gt));
						mat_proj->output_names.push_back(agg_l->group_names[k]);
						out_types.emplace_back(gt);
					}
					for (size_t k = 0; k < agg_l->expressions.size(); ++k)
					{
						const LogicalType at = agg_l->expressions[k]->return_type;
						mat_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_l->aggregate_index, yaap::ProjectionIndex{k}},
							"agg", agg_l->aggregate_names[k], at));
						mat_proj->output_names.push_back(agg_l->aggregate_names[k]);
						out_types.emplace_back(at);
					}
					if (mat_proj->expressions.empty())
					{
						mat_proj->expressions.push_back(MakeTypedInt32Const(1));
						mat_proj->output_names.push_back("__dummy");
						out_types.emplace_back(LogicalType::Integer());
					}
					mat_proj->estimated_cardinality = agg_l->estimated_cardinality;
					mat_proj->children.push_back(std::move(agg_l));

					yaap::TableIndex cte_ti = GenerateTableIndex();
					std::string cte_name = "__yaap_rollup_" + std::to_string(cte_ti.index);
					auto cte_l = std::make_unique<yaap::LogicalMaterializedCTE>(cte_ti, cte_name);
					cte_l->output_names = mat_proj->output_names;
					for (size_t k = 0; k < mat_proj->expressions.size(); ++k)
						cte_l->output_bindings.push_back(yaap::ColumnBinding{mat_proj->table_index, yaap::ProjectionIndex{k}});
					cte_tis[lvl] = cte_ti;
					cte_names[lvl] = cte_name;
					cte_out_names[lvl] = cte_l->output_names;
					cte_out_types[lvl] = std::move(out_types);
					cte_cards[lvl] = mat_proj->estimated_cardinality;
					cte_l->children.push_back(std::move(mat_proj));
					ctes.push_back(std::move(cte_l));
				}
				else
				{
					last_agg = std::move(agg_l);
				}
			}

			std::unique_ptr<yaap::LogicalOperator> union_tree;
			for (size_t lvl = 0; lvl < n_levels; ++lvl)
			{
				const auto &gset = gsets[ord[lvl]];
				auto proj_s = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
				std::unique_ptr<yaap::LogicalOperator> branch_in;
				yaap::TableIndex grp_ti{};
				yaap::TableIndex agg_ti{};
				size_t agg_col_offset = 0;

				if (lvl + 1 < n_levels)
				{
					yaap::TableIndex scan_ti = GenerateTableIndex();
					auto cte_ref = std::make_unique<yaap::LogicalCTERef>(
						scan_ti, cte_tis[lvl], cte_names[lvl]);
					cte_ref->output_names = cte_out_names[lvl];
					cte_ref->output_types = cte_out_types[lvl];
					cte_ref->estimated_cardinality = cte_cards[lvl];
					grp_ti = scan_ti;
					agg_ti = scan_ti;
					agg_col_offset = level_ngroups[lvl];
					branch_in = std::move(cte_ref);
				}
				else
				{
					grp_ti = last_agg->group_index;
					agg_ti = last_agg->aggregate_index;
					agg_col_offset = 0;
					branch_in = std::move(last_agg);
				}

				for (size_t g = 0; g < group_exprs.size(); ++g)
				{
					if (level_group_pos[lvl][g] >= 0)
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{grp_ti, yaap::ProjectionIndex{static_cast<size_t>(level_group_pos[lvl][g])}},
							"group", group_names[g], group_types[g]));
					}
					else
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
							"NULL", true, group_types[g]));
					}
				}
				for (size_t a = 0; a < agg_exprs.size(); ++a)
				{
					const auto &plan = agg_plans[a];
					if (plan.is_avg)
					{
						auto sum_ref = std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.sum_idx}},
							"agg", agg_names[a] + "__sum", plan.sum_type);
						auto cnt_ref = std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.cnt_idx}},
							"agg", agg_names[a] + "__cnt", LogicalType::Bigint());
						auto zero_i8 = std::make_unique<yaap::BoundConstantExpression>(
							yaap::core::Value::Bigint(0));
						auto nbf = FunctionRegistry::Instance().MakeNativeBoundFunction(
							NativeKernelId::kNullIf, "nullif",
							{LogicalType::Bigint(), LogicalType::Bigint()}, LogicalType::Bigint());
						auto nullif_fn = std::make_unique<yaap::BoundFunctionExpression>(
							"nullif", std::move(nbf), LogicalType::Bigint());
						nullif_fn->children.push_back(std::move(cnt_ref));
						nullif_fn->children.push_back(std::move(zero_i8));
						std::unique_ptr<yaap::Expression> num_expr = std::move(sum_ref);
						if (plan.final_type.id == LogicalTypeId::DECIMAL &&
							num_expr->return_type.IsIntegral())
						{
							num_expr = FunctionBinder::MakeExplicitCast(
								std::move(num_expr), LogicalType::Decimal(18, 0), type_registry_);
						}
						else if (plan.final_type.IsFloatingPoint() &&
								 !num_expr->return_type.IsFloatingPoint())
						{
							num_expr = FunctionBinder::MakeExplicitCast(
								std::move(num_expr), LogicalType::Double(), type_registry_);
						}
						proj_s->expressions.push_back(
							yaap::MakeBoundBinaryArith("/", std::move(num_expr), std::move(nullif_fn)));
					}
					else
					{
						proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg_ti, yaap::ProjectionIndex{agg_col_offset + plan.sum_idx}},
							"agg", agg_names[a], plan.final_type));
					}
				}
				for (size_t f = 0; f < unique_gfuncs.size(); ++f)
				{
					int32_t mask_val = 0;
					for (Index r : unique_gfuncs[f].refs)
						mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
					proj_s->expressions.push_back(MakeTypedInt32Const(mask_val));
				}
				proj_s->output_names = unified_names;
				proj_s->children.push_back(std::move(branch_in));
				PropagateUnaryCardinality(*proj_s);

				if (!union_tree)
				{
					union_tree = std::move(proj_s);
				}
				else
				{
					auto setop = std::make_unique<yaap::LogicalSetOperation>(
						GenerateTableIndex(), yaap::SetOperationType::UNION, true);
					setop->output_names = unified_names;
					const size_t card = union_tree->estimated_cardinality + proj_s->estimated_cardinality;
					setop->children.push_back(std::move(union_tree));
					setop->children.push_back(std::move(proj_s));
					setop->estimated_cardinality = card;
					union_tree = std::move(setop);
				}
			}

			if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
				static_cast<yaap::LogicalSetOperation *>(union_tree.get())->output_semantic_keys = unified_keys;
			else if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
				static_cast<yaap::LogicalProjection *>(union_tree.get())->output_semantic_keys = unified_keys;

			std::unique_ptr<yaap::LogicalOperator> wrapped = std::move(union_tree);
			for (size_t i = ctes.size(); i > 0; --i)
			{
				auto &cte_node = ctes[i - 1];
				cte_node->estimated_cardinality = wrapped->estimated_cardinality;
				cte_node->children.push_back(std::move(wrapped));
				wrapped = std::move(cte_node);
			}
			return wrapped;
		}

		/* General GROUPING SETS fallback: materialize input once in a CTE. */
		std::vector<const yaap::BoundColumnRefExpression *> input_refs;
		std::set<std::pair<size_t, size_t>> seen_input_refs;
		for (const auto &ge : group_exprs)
			CollectExprColRefs(ge.get(), input_refs, seen_input_refs);
		for (const auto &ae : agg_exprs)
			CollectExprColRefs(ae.get(), input_refs, seen_input_refs);

		auto input_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		std::vector<yaap::ColumnTypeInfo> cte_types;
		if (input_refs.empty())
		{
			input_proj->expressions.push_back(MakeTypedInt32Const(1));
			input_proj->output_names.push_back("__dummy");
			cte_types.emplace_back(LogicalType::Integer());
		}
		else
		{
			for (const auto *ref : input_refs)
			{
				input_proj->output_names.push_back(
					ref->column_name.empty()
						? "col" + std::to_string(input_proj->output_names.size() + 1)
						: ref->column_name);
				cte_types.emplace_back(ref->return_type);
				input_proj->expressions.push_back(ref->Clone());
			}
		}
		input_proj->children.push_back(std::move(input));
		PropagateUnaryCardinality(*input_proj);

		yaap::TableIndex cte_ti = GenerateTableIndex();
		std::string cte_name = "__yaap_gset_" + std::to_string(cte_ti.index);
		auto cte = std::make_unique<yaap::LogicalMaterializedCTE>(cte_ti, cte_name);
		cte->output_names = input_proj->output_names;
		for (size_t k = 0; k < input_proj->expressions.size(); ++k)
			cte->output_bindings.push_back(yaap::ColumnBinding{input_proj->table_index, yaap::ProjectionIndex{k}});
		const size_t cte_card = input_proj->estimated_cardinality;
		cte->children.push_back(std::move(input_proj));

		std::unique_ptr<yaap::LogicalOperator> union_tree;
		for (size_t s = 0; s < gsets.size(); ++s)
		{
			const auto &gset = gsets[s];
			yaap::TableIndex scan_ti = GenerateTableIndex();
			auto cte_ref = std::make_unique<yaap::LogicalCTERef>(scan_ti, cte_ti, cte_name);
			cte_ref->output_names = cte->output_names;
			cte_ref->output_types = cte_types;
			cte_ref->estimated_cardinality = cte_card;

			std::map<std::pair<size_t, size_t>, yaap::ColumnBinding> bmap;
			for (size_t k = 0; k < input_refs.size(); ++k)
				bmap[{input_refs[k]->binding.table_index.index, input_refs[k]->binding.column_index.index}] =
					yaap::ColumnBinding{scan_ti, yaap::ProjectionIndex{k}};

			auto agg_s = std::make_unique<yaap::LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());
			std::vector<ssize_t> group_pos(group_exprs.size(), -1);
			for (size_t g = 0; g < group_exprs.size(); ++g)
			{
				if (gset.find(group_refs[g]) != gset.end())
				{
					group_pos[g] = static_cast<ssize_t>(agg_s->groups.size());
					agg_s->groups.push_back(CloneExprWithBindingMap(group_exprs[g].get(), bmap));
					agg_s->raw_group_keys.push_back(raw_group_keys[g]);
					agg_s->group_names.push_back(group_names[g]);
				}
			}
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				agg_s->expressions.push_back(CloneExprWithBindingMap(agg_exprs[a].get(), bmap));
				agg_s->raw_aggregate_keys.push_back(raw_agg_keys[a]);
				agg_s->aggregate_names.push_back(agg_names[a]);
			}
			agg_s->children.push_back(std::move(cte_ref));
			if (agg_s->groups.empty())
				agg_s->estimated_cardinality = 1;
			else
				PropagateUnaryCardinality(*agg_s);

			auto proj_s = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
			for (size_t g = 0; g < group_exprs.size(); ++g)
			{
				if (group_pos[g] >= 0)
				{
					proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg_s->group_index, yaap::ProjectionIndex{static_cast<size_t>(group_pos[g])}},
						"group", group_names[g], group_types[g]));
				}
				else
				{
					proj_s->expressions.push_back(std::make_unique<yaap::BoundConstantExpression>(
						"NULL", true, group_types[g]));
				}
			}
			for (size_t a = 0; a < agg_exprs.size(); ++a)
			{
				proj_s->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg_s->aggregate_index, yaap::ProjectionIndex{a}},
					"agg", agg_names[a], agg_exprs[a]->return_type));
			}
			for (size_t f = 0; f < unique_gfuncs.size(); ++f)
			{
				int32_t mask_val = 0;
				for (Index r : unique_gfuncs[f].refs)
					mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
				proj_s->expressions.push_back(MakeTypedInt32Const(mask_val));
			}
			proj_s->output_names = unified_names;
			proj_s->children.push_back(std::move(agg_s));
			PropagateUnaryCardinality(*proj_s);

			if (!union_tree)
			{
				union_tree = std::move(proj_s);
			}
			else
			{
				auto setop = std::make_unique<yaap::LogicalSetOperation>(
					GenerateTableIndex(), yaap::SetOperationType::UNION, true);
				setop->output_names = unified_names;
				const size_t card = union_tree->estimated_cardinality + proj_s->estimated_cardinality;
				setop->children.push_back(std::move(union_tree));
				setop->children.push_back(std::move(proj_s));
				setop->estimated_cardinality = card;
				union_tree = std::move(setop);
			}
		}

		if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
			static_cast<yaap::LogicalSetOperation *>(union_tree.get())->output_semantic_keys = unified_keys;
		else if (union_tree->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
			static_cast<yaap::LogicalProjection *>(union_tree.get())->output_semantic_keys = unified_keys;
		cte->estimated_cardinality = union_tree->estimated_cardinality;
		cte->children.push_back(std::move(union_tree));
		return cte;
	}

	auto aggregate = std::make_unique<yaap::LogicalAggregate>(
		GenerateTableIndex(), GenerateTableIndex());

	ListCell *lc;
	foreach(lc, pg_query->groupClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Group reference not found in targetList");
		auto group_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
		PromoteScalarSubqueryExpression(group_expr, input, *this);
		aggregate->groups.push_back(std::move(group_expr));
		aggregate->raw_group_keys.push_back(raw_group_key);
		aggregate->group_names.push_back(
			tle->resname ? tle->resname : DerivedColumnName(aggregate->groups.back().get(), aggregate->group_names.size()));
	}

	auto aggrefs = CollectQueryAggregates(pg_query);
	std::set<std::string> aggregate_fingerprints;
	for (auto *aggref : aggrefs)
	{
		auto aggregate_expr = BindExpression(reinterpret_cast<::Node *>(aggref));
		const std::string raw_fp = ExpressionSemanticKey(aggregate_expr.get());
		if (!aggregate_fingerprints.insert(raw_fp).second)
			continue;
		PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
		aggregate->expressions.push_back(std::move(aggregate_expr));
		aggregate->raw_aggregate_keys.push_back(raw_fp);
		aggregate->aggregate_names.push_back(
			DerivedColumnName(aggregate->expressions.back().get(), aggregate->aggregate_names.size()));
	}

	aggregate->children.push_back(std::move(input));
	if (aggregate->groups.empty())
		aggregate->estimated_cardinality = 1;
	else
		PropagateUnaryCardinality(*aggregate);
	return aggregate;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindHaving(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->havingQual == nullptr)
		return input;

	auto having_filter = std::make_unique<yaap::LogicalFilter>();
	auto having_expr = BindExpression(pg_query->havingQual);
	if (!having_expr)
		throw yaap::UnsupportedQueryException("Failed to bind HAVING condition");
	having_expr = RewriteToProducedBinding(input.get(), std::move(having_expr));
	PromoteScalarSubqueryExpression(having_expr, input, *this);
	having_filter->expressions.push_back(std::move(having_expr));
	having_filter->children.push_back(std::move(input));
	PropagateUnaryCardinality(*having_filter);
	return having_filter;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindWindow(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (!pg_query->hasWindowFuncs)
		return input;

	std::vector<std::pair<::WindowFunc *, std::string>> collected;
	ListCell *lc;
	foreach(lc, pg_query->targetList)
	{
		TargetEntry *te = static_cast<TargetEntry *>(lfirst(lc));
		if (!te || !te->expr)
			continue;
		std::string name = (!te->resjunk && te->resname) ? std::string(te->resname) : std::string{};
		CollectWindowFuncsInNode(reinterpret_cast<::Node *>(te->expr), name, collected);
	}
	if (collected.empty())
		return input;

	std::vector<Index> winref_order;
	for (const auto &item : collected)
	{
		if (std::find(winref_order.begin(), winref_order.end(), item.first->winref) == winref_order.end())
			winref_order.push_back(item.first->winref);
	}

	for (Index winref : winref_order)
	{
		auto *window_clause = FindWindowClause(pg_query, winref);
		if (!window_clause)
			throw yaap::UnsupportedQueryException("Window clause not found");

		auto window = std::make_unique<yaap::LogicalWindow>(GenerateTableIndex());
		window->winref = winref;

		const int fopts = window_clause->frameOptions;
		yaap::WindowFrameMode frame_mode = (fopts & FRAMEOPTION_ROWS)
			? yaap::WindowFrameMode::ROWS
			: yaap::WindowFrameMode::RANGE;
		if (fopts & FRAMEOPTION_GROUPS)
			throw yaap::UnsupportedQueryException("Unsupported window frame mode: GROUPS");
		if (fopts & (FRAMEOPTION_EXCLUDE_CURRENT_ROW |
					 FRAMEOPTION_EXCLUDE_GROUP |
					 FRAMEOPTION_EXCLUDE_TIES))
			throw yaap::UnsupportedQueryException("Unsupported window frame EXCLUDE clause");
		yaap::WindowFrameBound frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
		yaap::WindowFrameBound frame_end = yaap::WindowFrameBound::CURRENT_ROW;
		int64_t start_offset = 0;
		int64_t end_offset = 0;

		if (!(fopts & FRAMEOPTION_NONDEFAULT))
		{
			frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
			frame_end = (window_clause->orderClause == nullptr)
				? yaap::WindowFrameBound::UNBOUNDED_FOLLOWING
				: yaap::WindowFrameBound::CURRENT_ROW;
		}
		else
		{
			if (fopts & FRAMEOPTION_START_UNBOUNDED_PRECEDING)
				frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
			else if (fopts & FRAMEOPTION_START_OFFSET_PRECEDING)
			{
				frame_start = yaap::WindowFrameBound::OFFSET_PRECEDING;
				if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame start offset");
			}
			else if (fopts & FRAMEOPTION_START_CURRENT_ROW)
				frame_start = yaap::WindowFrameBound::CURRENT_ROW;
			else if (fopts & FRAMEOPTION_START_OFFSET_FOLLOWING)
			{
				frame_start = yaap::WindowFrameBound::OFFSET_FOLLOWING;
				if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame start offset");
			}

			if (fopts & FRAMEOPTION_END_UNBOUNDED_FOLLOWING)
				frame_end = yaap::WindowFrameBound::UNBOUNDED_FOLLOWING;
			else if (fopts & FRAMEOPTION_END_OFFSET_PRECEDING)
			{
				frame_end = yaap::WindowFrameBound::OFFSET_PRECEDING;
				if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame end offset");
			}
			else if (fopts & FRAMEOPTION_END_CURRENT_ROW)
				frame_end = yaap::WindowFrameBound::CURRENT_ROW;
			else if (fopts & FRAMEOPTION_END_OFFSET_FOLLOWING)
			{
				frame_end = yaap::WindowFrameBound::OFFSET_FOLLOWING;
				if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
					throw yaap::UnsupportedQueryException("Unsupported window frame end offset");
			}
		}

		foreach(lc, window_clause->partitionClause)
		{
			auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Window partition ref not found in targetList");
			auto pexpr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!pexpr)
				throw yaap::UnsupportedQueryException("Failed to bind window partition expression");
			PromoteScalarSubqueryExpression(pexpr, input, *this);
			pexpr = RewriteToProducedBinding(input.get(), std::move(pexpr));
			window->partitions.push_back(std::move(pexpr));
		}

		foreach(lc, window_clause->orderClause)
		{
			auto *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("Window order ref not found in targetList");
			yaap::OrderByNode order_node;
			order_node.nulls_first = sgc->nulls_first;
			bool asc = true;
			if (pg_yaap_compat_is_ordering_op_asc(sgc->sortop, &asc))
				order_node.ascending = asc;
			order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind window order expression");
			PromoteScalarSubqueryExpression(order_node.expression, input, *this);
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
			window->orders.push_back(std::move(order_node));
		}

		for (const auto &item : collected)
		{
			::WindowFunc *window_func = item.first;
			if (window_func->winref != winref)
				continue;
			const std::string function_name = LookupProcNameStr(window_func->winfnoid);
			const yaap::WindowFunctionKind kind = FunctionBinder::ClassifyWindow(function_name);
			if (!IsExecutorSupportedWindowKind(kind))
				throw yaap::UnsupportedQueryException("Unsupported window function: " + function_name);

			yaap::WindowExprNode wnode;
			wnode.function_name = function_name;
			wnode.kind = kind;
			const LogicalType base_ret_lt = TypeBinder::BindType(
				static_cast<uint32_t>(window_func->wintype),
				-1,
				static_cast<uint32_t>(window_func->wincollid),
				type_registry_).logical_type;
			wnode.output_name = !item.second.empty()
				? item.second
				: ("window" + std::to_string(window->output_names.size() + 1));
			wnode.frame_mode = frame_mode;
			wnode.frame_start = frame_start;
			wnode.frame_end = frame_end;
			wnode.start_offset = start_offset;
			wnode.end_offset = end_offset;
			ListCell *alc;
			foreach(alc, window_func->args)
			{
				auto arg_expr = BindExpression(static_cast<::Node *>(lfirst(alc)));
				if (!arg_expr)
					throw yaap::UnsupportedQueryException("Failed to bind WindowFunc argument");
				PromoteScalarSubqueryExpression(arg_expr, input, *this);
				arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr));
				wnode.args.push_back(std::move(arg_expr));
			}
			wnode.return_type = ComputeWindowReturnType(kind, base_ret_lt, wnode.args);

			bool duplicate = false;
			for (const auto &existing : window->window_exprs)
			{
				if (existing.function_name == wnode.function_name &&
					existing.args.size() == wnode.args.size())
				{
					bool all_same = true;
					for (size_t a = 0; a < existing.args.size(); ++a)
					{
						if (ExpressionSemanticKey(existing.args[a].get()) !=
							ExpressionSemanticKey(wnode.args[a].get()))
						{
							all_same = false;
							break;
						}
					}
					if (all_same) { duplicate = true; break; }
				}
			}
			if (duplicate)
				continue;

			window->function_names.push_back(wnode.function_name);
			window->output_names.push_back(wnode.output_name);
			window->window_exprs.push_back(std::move(wnode));
		}

		window->children.push_back(std::move(input));
		PropagateUnaryCardinality(*window);
		input = std::move(window);
	}
	return input;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindProjection(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->targetList == nullptr)
		return input;

	auto projection = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
	ListCell *lc;
	foreach(lc, pg_query->targetList)
	{
		TargetEntry *te = static_cast<TargetEntry *>(lfirst(lc));
		if (te->resjunk)
			continue;

		auto proj_expr = BindExpression(reinterpret_cast<::Node *>(te->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		PromoteScalarSubqueryExpression(proj_expr, input, *this);
		projection->expressions.push_back(std::move(proj_expr));
		projection->output_names.push_back(
			te->resname ? te->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
	}

	if (pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr)
	{
		std::vector<TargetEntry *> seen_junk;
		foreach(lc, pg_query->sortClause)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle == nullptr || !tle->resjunk)
				continue;
			bool dup = false;
			for (TargetEntry *prev : seen_junk)
			{
				if (prev == tle) { dup = true; break; }
			}
			if (dup)
				continue;
			seen_junk.push_back(tle);
			auto proj_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!proj_expr)
				throw yaap::UnsupportedQueryException("Failed to bind sort-junk projection expression");
			PromoteScalarSubqueryExpression(proj_expr, input, *this);
			proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
			projection->expressions.push_back(std::move(proj_expr));
			projection->output_names.push_back(
				tle->resname ? tle->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
		}
	}

	projection->children.push_back(std::move(input));
	PropagateUnaryCardinality(*projection);
	return projection;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindDistinct(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->distinctClause == nullptr)
		return input;
	if (pg_query->hasDistinctOn)
		throw yaap::UnsupportedQueryException("DISTINCT ON is not supported");

	auto distinct = std::make_unique<yaap::LogicalDistinct>();
	ListCell *lc;
	foreach(lc, pg_query->distinctClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Distinct reference not found in targetList");

		auto distinct_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!distinct_expr)
			throw yaap::UnsupportedQueryException("Failed to bind DISTINCT expression");
		PromoteScalarSubqueryExpression(distinct_expr, input, *this);
		distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr));
		distinct->expressions.push_back(std::move(distinct_expr));
	}

	distinct->children.push_back(std::move(input));
	PropagateUnaryCardinality(*distinct);
	return distinct;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindOrder(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->sortClause == nullptr)
		return input;

	auto order_op = std::make_unique<yaap::LogicalOrder>();
	ListCell *lc;
	foreach(lc, pg_query->sortClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Sort reference not found in targetList");

		yaap::OrderByNode order_node;
		order_node.nulls_first = sgc->nulls_first;
		bool asc = true;
		if (pg_yaap_compat_is_ordering_op_asc(sgc->sortop, &asc))
			order_node.ascending = asc;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
		{
			order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind order by expression");
			PromoteScalarSubqueryExpression(order_node.expression, input, *this);
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
		}
		order_op->orders.push_back(std::move(order_node));
	}

	order_op->children.push_back(std::move(input));
	PropagateUnaryCardinality(*order_op);
	return order_op;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindLimit(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->limitCount == nullptr && pg_query->limitOffset == nullptr)
		return input;

	auto limit = std::make_unique<yaap::LogicalLimit>();
	/* LIMITOPTION_WITH_TIES is only accepted by the parser together with an
	 * ORDER BY clause; the final ordered emission extends the window by all
	 * peers of the last row. */
	limit->limit_with_ties = (pg_query->limitOption == LIMIT_OPTION_WITH_TIES);
	if (pg_query->limitCount != nullptr)
	{
		limit->limit_count = BindExpression(pg_query->limitCount);
		if (!limit->limit_count)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT count");
	}
	if (pg_query->limitOffset != nullptr)
	{
		limit->limit_offset = BindExpression(pg_query->limitOffset);
		if (!limit->limit_offset)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT offset");
	}

	limit->children.push_back(std::move(input));
	PropagateUnaryCardinality(*limit);
	return limit;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindQuery(::Query *pg_query)
{
	if (!pg_query)
		throw yaap::UnsupportedQueryException("Null Query node");
	if (pg_query->commandType != CMD_SELECT)
		throw yaap::UnsupportedQueryException("Only SELECT is supported");
	if (pg_query->hasRowSecurity)
		throw yaap::UnsupportedQueryException("Unsupported query shape: row-level security enabled");
	if (pg_query->rowMarks != NIL)
		throw yaap::UnsupportedQueryException("Unsupported query shape: FOR UPDATE/SHARE row locking");
	if (!pg_query->jointree)
		throw yaap::UnsupportedQueryException("Query missing jointree");

	ListCell *rte_check_lc = nullptr;
	foreach(rte_check_lc, pg_query->rtable)
	{
		auto *rte = static_cast<RangeTblEntry *>(lfirst(rte_check_lc));
		if (!rte)
			continue;
		if (rte->securityQuals != NIL)
			throw yaap::UnsupportedQueryException("Unsupported query shape: RTE securityQuals present");
		if (rte->security_barrier)
			throw yaap::UnsupportedQueryException("Unsupported query shape: security_barrier view");
		if (rte->tablesample != nullptr)
			throw yaap::UnsupportedQueryException("Unsupported query shape: TABLESAMPLE clause");
		if (rte->lateral)
			throw yaap::UnsupportedQueryException("Unsupported query shape: LATERAL RTE");
		if (rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
			RecordReferencedRelid(static_cast<uint32_t>(rte->relid));
	}

	rtable_ = pg_query->rtable;
	rteperminfos_ = pg_query->rteperminfos;
	std::vector<::CommonTableExpr *> current_cte_scope;
	ListCell *cte_lc;
	foreach(cte_lc, pg_query->cteList)
		current_cte_scope.push_back(static_cast<CommonTableExpr *>(lfirst(cte_lc)));
	cte_scopes_.push_back(std::move(current_cte_scope));

	std::unique_ptr<yaap::LogicalOperator> plan;
	if (pg_query->setOperations != nullptr)
	{
		plan = BindSetOperation(pg_query, pg_query->setOperations);
	}
	else if (pg_query->jointree->fromlist == nullptr ||
			 list_length(pg_query->jointree->fromlist) == 0)
	{
		bool has_scalar_sublink = false;
		if (pg_query->jointree->quals == nullptr &&
			!pg_query->hasAggs &&
			!pg_query->hasWindowFuncs &&
			pg_query->groupClause == nullptr &&
			pg_query->targetList != nullptr)
		{
			std::function<bool(::Node *)> find_sublink = [&](::Node *n) -> bool {
				if (!n) return false;
				if (IsA(n, SubLink))
					return reinterpret_cast<SubLink *>(n)->subLinkType == EXPR_SUBLINK;
				if (IsA(n, OpExpr))
				{
					ListCell *c;
					foreach(c, reinterpret_cast<OpExpr *>(n)->args)
						if (find_sublink(static_cast<::Node *>(lfirst(c)))) return true;
				}
				else if (IsA(n, FuncExpr))
				{
					ListCell *c;
					foreach(c, reinterpret_cast<FuncExpr *>(n)->args)
						if (find_sublink(static_cast<::Node *>(lfirst(c)))) return true;
				}
				else if (IsA(n, CoalesceExpr))
				{
					ListCell *c;
					foreach(c, reinterpret_cast<CoalesceExpr *>(n)->args)
						if (find_sublink(static_cast<::Node *>(lfirst(c)))) return true;
				}
				else if (IsA(n, RelabelType))
					return find_sublink(reinterpret_cast<::Node *>(reinterpret_cast<RelabelType *>(n)->arg));
				else if (IsA(n, CoerceViaIO))
					return find_sublink(reinterpret_cast<::Node *>(reinterpret_cast<CoerceViaIO *>(n)->arg));
				return false;
			};
			ListCell *tlc;
			foreach(tlc, pg_query->targetList)
			{
				auto *te = static_cast<TargetEntry *>(lfirst(tlc));
				if (te && !te->resjunk && find_sublink(reinterpret_cast<::Node *>(te->expr)))
				{
					has_scalar_sublink = true;
					break;
				}
			}
		}
		if (!has_scalar_sublink)
			throw yaap::UnsupportedQueryException("Unsupported query shape: empty FROM list");
	}
	else
	{
		plan = BindFromExprList(pg_query->jointree->fromlist);
		if (!plan)
			throw yaap::UnsupportedQueryException("Failed to bind FROM list");
	}

	if (pg_query->jointree->quals != nullptr)
	{
		auto filter_expr = BindExpression(pg_query->jointree->quals);
		if (!filter_expr)
			throw yaap::UnsupportedQueryException("Failed to bind WHERE condition");
		std::vector<std::unique_ptr<yaap::Expression>> where_filters;
		std::function<void(std::unique_ptr<yaap::Expression>)> flatten_and =
			[&](std::unique_ptr<yaap::Expression> expr) {
				if (expr && expr->type == yaap::ExpressionType::BOUND_CONJUNCTION &&
					static_cast<yaap::BoundConjunctionExpression *>(expr.get())->conjunction_kind == yaap::ConjunctionKind::AND)
				{
					for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expr.get())->children)
						flatten_and(std::move(ch));
					return;
				}
				if (expr)
					where_filters.push_back(std::move(expr));
			};
		flatten_and(std::move(filter_expr));

		std::vector<std::unique_ptr<yaap::Expression>> remaining_filters;
		for (auto &we : where_filters)
		{
			auto *top_subq = ExtractTopLevelSubquery(we.get());
			if (top_subq)
			{
				const bool negated = IsNotConjunction(we.get());
				plan = BuildDependentJoin(*this, std::move(plan), top_subq, negated);
				continue;
			}
			PromoteScalarSubqueryExpression(we, plan, *this);
			remaining_filters.push_back(std::move(we));
		}
		if (!remaining_filters.empty())
		{
			auto wf = std::make_unique<yaap::LogicalFilter>();
			wf->expressions = std::move(remaining_filters);
			wf->children.push_back(std::move(plan));
			PropagateUnaryCardinality(*wf);
			plan = std::move(wf);
		}
	}

	plan = BindAggregate(pg_query, std::move(plan));
	plan = BindHaving(pg_query, std::move(plan));
	plan = BindWindow(pg_query, std::move(plan));
	plan = BindProjection(pg_query, std::move(plan));

	yaap::LogicalProjection *inner_proj =
		(plan != nullptr && plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
			? static_cast<yaap::LogicalProjection *>(plan.get())
			: nullptr;
	size_t visible_proj_count = 0;
	if (pg_query->targetList != nullptr)
	{
		ListCell *vlc = nullptr;
		foreach(vlc, pg_query->targetList)
		{
			auto *te = reinterpret_cast<TargetEntry *>(lfirst(vlc));
			if (te != nullptr && !te->resjunk)
				++visible_proj_count;
		}
	}
	const bool need_strip_sort_junk =
		inner_proj != nullptr &&
		visible_proj_count > 0 &&
		inner_proj->expressions.size() > visible_proj_count;
	const yaap::TableIndex inner_proj_table =
		inner_proj != nullptr ? inner_proj->table_index : yaap::TableIndex{0};
	std::vector<std::string> visible_names;
	std::vector<LogicalType> visible_types;
	if (need_strip_sort_junk)
	{
		visible_names.assign(
			inner_proj->output_names.begin(),
			inner_proj->output_names.begin() + static_cast<ptrdiff_t>(visible_proj_count));
		for (size_t i = 0; i < visible_proj_count; ++i)
			visible_types.push_back(inner_proj->expressions[i]->return_type);
	}

	plan = BindDistinct(pg_query, std::move(plan));
	plan = BindOrder(pg_query, std::move(plan));
	plan = BindLimit(pg_query, std::move(plan));

	if (need_strip_sort_junk)
	{
		auto outer_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		for (size_t i = 0; i < visible_proj_count; ++i)
		{
			outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{inner_proj_table, yaap::ProjectionIndex{i}},
				"proj", visible_names[i], visible_types[i]));
			outer_proj->output_names.push_back(visible_names[i]);
		}
		outer_proj->children.push_back(std::move(plan));
		PropagateUnaryCardinality(*outer_proj);
		plan = std::move(outer_proj);
	}

	return plan;
}

}  // namespace yaap::adapter::postgres
