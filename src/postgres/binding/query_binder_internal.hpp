#pragma once

extern "C" {
#include "postgres.h"
#include "access/htup_details.h"
#include "access/relation.h"
#include "access/stratnum.h"
#include "access/sysattr.h"
#include "access/transam.h"
#include "catalog/pg_aggregate.h"
#include "catalog/pg_am_d.h"
#include "catalog/pg_class.h"
#include "catalog/pg_collation_d.h"
#include "catalog/pg_inherits.h"
#include "catalog/pg_language.h"
#include "catalog/pg_operator.h"
#include "catalog/pg_proc.h"
#include "catalog/pg_statistic.h"
#include "catalog/pg_type.h"
#include "fmgr.h"
#include "mb/pg_wchar.h"
#include "miscadmin.h"
#include "nodes/makefuncs.h"
#include "nodes/nodeFuncs.h"
#include "nodes/params.h"
#include "nodes/parsenodes.h"
#include "nodes/primnodes.h"
#include "nodes/value.h"
#include "optimizer/optimizer.h"
#include "optimizer/plancat.h"
#include "partitioning/partbounds.h"
#include "partitioning/partdesc.h"
#include "rewrite/rewriteHandler.h"
#include "rewrite/rewriteManip.h"
#include "utils/acl.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/datum.h"
#include "utils/fmgroids.h"
#include "utils/fmgrprotos.h"
#include "utils/lsyscache.h"
#include "utils/memutils.h"
#include "utils/numeric.h"
#include "utils/partcache.h"
#include "utils/rel.h"
#include "utils/resowner.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
#include "utils/typcache.h"
#include "utils/uuid.h"
#include "postgres/compat/pg_compat.h"
}

#include "postgres/binding/query_binder.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/functions/function_binder.hpp"
#include "postgres/types/pg_edge_codec.hpp"
#include "postgres/types/pg_numeric_layout.h"
#include "postgres/types/type_binder.hpp"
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

namespace yaap::postgres {

using yaap::core::BoundFunction;
using yaap::core::CmpKind;
using yaap::core::FunctionRegistry;
using yaap::core::LogicalType;
using yaap::core::LogicalTypeId;
using yaap::core::NativeKernelId;
using yaap::core::PhysicalType;
using yaap::core::TypeRegistry;


namespace binder_detail {

inline Oid
SafeExprType(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprType(expr); });
}

inline int32
SafeExprTypmod(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprTypmod(expr); });
}

inline Oid
SafeExprCollation(const ::Node *expr)
{
	return InvokePgKernelCall([expr]() { return exprCollation(expr); });
}

inline std::string
LookupOpNameStr(Oid opno)
{
	ScopedPallocPtr<char> nm(InvokePgKernelCall([&]() { return get_opname(opno); }));
	if (!nm)
		return "";
	return std::string(nm.get());
}

inline bool
IsPlanTimeNullBoundExpr(const yaap::Expression *e) noexcept
{
	while (e != nullptr && e->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
		if (cast->try_cast)
			return false;
		e = cast->child.get();
	}
	if (e == nullptr || e->type != yaap::ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const yaap::BoundConstantExpression *>(e);
	return c->IsNull();
}

inline std::string
LookupProcNameStr(Oid fn_oid)
{
	ScopedPallocPtr<char> nm(InvokePgKernelCall([&]() { return get_func_name(fn_oid); }));
	if (!nm)
		return "";
	return std::string(nm.get());
}


inline bool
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
		case yaap::WindowFunctionKind::FIRST_VALUE:
		case yaap::WindowFunctionKind::LAST_VALUE:
		case yaap::WindowFunctionKind::NTH_VALUE:
		case yaap::WindowFunctionKind::NTILE:
		case yaap::WindowFunctionKind::PERCENT_RANK:
		case yaap::WindowFunctionKind::CUME_DIST:
			return true;
		default:
			return false;
	}
}


inline std::unique_ptr<yaap::BoundConstantExpression>
MakeTypedBoolConst(bool val)
{
	return std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Boolean(val, val ? "true" : "false"));
}


inline std::unique_ptr<yaap::BoundConstantExpression>
MakeTypedInt32Const(int32_t val)
{
	return std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Integer(val));
}


inline std::unique_ptr<yaap::BoundFunctionExpression>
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


inline std::unique_ptr<yaap::BoundFunctionExpression>
MakeBoolNotExpr(std::unique_ptr<yaap::Expression> arg)
{
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		NativeKernelId::kBoolNot, "bool_not", {LogicalType::Boolean()}, LogicalType::Boolean());
	auto fn = std::make_unique<yaap::BoundFunctionExpression>("bool_not", std::move(bf), LogicalType::Boolean());
	fn->children.push_back(std::move(arg));
	return fn;
}

inline std::unique_ptr<yaap::BoundFunctionExpression>
MakeBoolIsFalseExpr(bool invert, std::unique_ptr<yaap::Expression> arg)
{
	const NativeKernelId kid = invert ? NativeKernelId::kIsNotFalse : NativeKernelId::kIsFalse;
	const char *nm = invert ? "is_not_false" : "is_false";
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		kid, nm, {LogicalType::Boolean()}, LogicalType::Boolean());
	auto fn = std::make_unique<yaap::BoundFunctionExpression>(nm, std::move(bf), LogicalType::Boolean());
	fn->children.push_back(std::move(arg));
	return fn;
}

std::unique_ptr<yaap::Expression> ExpandDistinctExprCase(
    std::unique_ptr<yaap::Expression> eq_expr);
std::unique_ptr<yaap::Expression> ExpandNullIfCase(
    std::unique_ptr<yaap::Expression> a,
    std::unique_ptr<yaap::Expression> b,
    uint32_t opfuncid,
    uint32_t inputcollid,
    bool reconcile_untyped_dec,
    LogicalType ret_lt,
    TypeRegistry &reg);
std::unique_ptr<yaap::Expression> ExpandScalarArrayOp(
    std::unique_ptr<yaap::Expression> lhs,
    std::vector<std::unique_ptr<yaap::Expression>> elems,
    bool use_or,
    const std::string &opname,
    uint32_t opfuncid,
    uint32_t inputcollid,
    TypeRegistry &reg);


struct RowComparePairMeta {
	uint32_t lt_opno = 0;
	uint32_t lt_func = 0;
	uint32_t gt_opno = 0;
	uint32_t gt_func = 0;
	uint32_t eq_opno = 0;
	uint32_t eq_func = 0;
	uint32_t last_opno = 0;
	uint32_t last_func = 0;
	uint32_t input_collid = 0;
};

std::unique_ptr<yaap::Expression> ExpandRowCompareExpr(
	int cmptype,
	const std::vector<RowComparePairMeta> &pairs,
	std::vector<std::unique_ptr<yaap::Expression>> &largs,
	std::vector<std::unique_ptr<yaap::Expression>> &rargs,
	TypeRegistry &reg);

struct ProducedOutput {
	yaap::ColumnBinding binding;
	std::string name;
	std::string semantic_key;
	std::string raw_semantic_key;
	std::string table_name;
	bool has_source_binding = false;
	bool not_null = false;
	LogicalType logical_type = LogicalType::Invalid();
	yaap::ColumnBinding source_binding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
};

inline bool
IsIndeterminateCollatableType(Oid type_oid, Oid coll_oid)
{
	return !OidIsValid(coll_oid) &&
		   InvokePgKernelCall([&]() { return type_is_collatable(type_oid); });
}

inline void
ClearIndeterminateCollationCaps(Oid type_oid, Oid coll_oid, LogicalType &lt)
{
	if (IsIndeterminateCollatableType(type_oid, coll_oid))
	{
		lt.capabilities &= static_cast<uint8_t>(
			~(yaap::core::kCapByteHashEq | yaap::core::kCapByteOrderable));
		lt.collation_tag = 0;
	}
}

inline bool
SameBinding(yaap::ColumnBinding left, yaap::ColumnBinding right)
{
	return left.table_index.index == right.table_index.index &&
	       left.column_index.index == right.column_index.index;
}

yaap::LogicalOperator *SkipTransparentOperators(yaap::LogicalOperator *input);
std::vector<ProducedOutput> CollectProducedOutputs(
    yaap::LogicalOperator *input,
    const BinderSharedState *state);
std::vector<::Aggref *> CollectQueryAggregates(const ::Query *pg_query);
std::vector<yaap::ColumnBinding> CollectCorrelatedColumnsFromPlan(
    yaap::LogicalOperator *op,
    const std::set<size_t> &allowed_tables);
void CollectOutputTables(yaap::LogicalOperator *op, std::set<size_t> &table_indexes);

std::unique_ptr<yaap::Expression> CastOrAdoptType(
    std::unique_ptr<yaap::Expression> expr,
    const LogicalType &target,
    TypeRegistry &reg);
bool ExpressionContainsSubquery(const yaap::Expression *expr);
std::string ExpressionSemanticKey(yaap::Expression *expression);
std::string DerivedColumnName(yaap::Expression *expression, size_t index);
LogicalType ComputeWindowReturnType(yaap::WindowFunctionKind kind,
                                    const LogicalType &pg_bound_ret,
                                    const std::vector<std::unique_ptr<yaap::Expression>> &args);
void CoerceLagLeadArgs(yaap::WindowFunctionKind kind,
                       std::vector<std::unique_ptr<yaap::Expression>> &args,
                       TypeRegistry &reg);
bool IsGuaranteedNonThrowingSubplan(const yaap::LogicalOperator *op) noexcept;
bool PromoteScalarSubqueryExpression(std::unique_ptr<yaap::Expression> &expression,
                                     std::unique_ptr<yaap::LogicalOperator> &input,
                                     QueryBinder &binder);
bool PromoteScalarSubqueryExpressionWithGuard(std::unique_ptr<yaap::Expression> &expression,
                                              std::unique_ptr<yaap::LogicalOperator> &input,
                                              QueryBinder &binder,
                                              const yaap::Expression *active_guard);
std::unique_ptr<yaap::LogicalOperator> BindFilterWithSubqueries(
    QueryBinder &binder,
    std::unique_ptr<yaap::LogicalOperator> plan,
    std::unique_ptr<yaap::Expression> expr,
    bool allow_onetime_gate = false);
std::unique_ptr<yaap::Expression> RewriteToProducedBinding(
    yaap::LogicalOperator *input,
    std::unique_ptr<yaap::Expression> expression,
    const BinderSharedState *state);
std::unique_ptr<yaap::LogicalOperator> WrapArraySublinkPlan(
    QueryBinder &binder,
    std::unique_ptr<yaap::LogicalOperator> sub_plan,
    const LogicalType &sublink_lt,
    std::unique_ptr<yaap::BoundConstantExpression> empty_arr_const);

}  // namespace binder_detail

}  // namespace yaap::postgres
