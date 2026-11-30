extern "C" {
#include "postgres.h"
#include "catalog/pg_aggregate.h"
#include "catalog/pg_class.h"
#include "catalog/pg_operator.h"
#include "catalog/pg_proc.h"
#include "catalog/pg_type.h"
#include "access/relation.h"
#include "access/htup_details.h"
#include "access/stratnum.h"
#include "nodes/parsenodes.h"
#include "nodes/primnodes.h"
#include "nodes/nodeFuncs.h"
#include "nodes/value.h"
#include "optimizer/optimizer.h"
#include "optimizer/plancat.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/datetime.h"
#include "utils/lsyscache.h"
#include "utils/rel.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
}

#include "yaap_adapter.hpp"

#include <algorithm>
#include <map>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <string>
#include <sstream>
#include <set>
#include <stdexcept>
#include <utility>

namespace yaap {

namespace {

bool TryFoldDateIntervalConst(const char* date_str,
                              const char* interval_str,
                              bool is_add,
                              Oid& out_type_oid,
                              std::string& out_value) {
    char formatted[128];
    formatted[0] = '\0';
    Oid result_oid = InvalidOid;
    bool ok = false;
    PG_TRY();
    {
        Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char*>(date_str)));
        Datum iv = DirectFunctionCall3(interval_in,
                                       CStringGetDatum(const_cast<char*>(interval_str)),
                                       InvalidOid,
                                       -1);
        Datum ts_datum = is_add
            ? DirectFunctionCall2(date_pl_interval, d, iv)
            : DirectFunctionCall2(date_mi_interval, d, iv);
        Timestamp ts = DatumGetTimestamp(ts_datum);
        Datum d_trunc = DirectFunctionCall1(timestamp_date, ts_datum);
        Datum ts_roundtrip = DirectFunctionCall1(date_timestamp, d_trunc);
        char* str = nullptr;
        if (DatumGetTimestamp(ts_roundtrip) == ts) {
            result_oid = DATEOID;
            str = DatumGetCString(DirectFunctionCall1(date_out, d_trunc));
        } else {
            result_oid = TIMESTAMPOID;
            str = DatumGetCString(DirectFunctionCall1(timestamp_out, ts_datum));
        }
        if (str != nullptr) {
            std::snprintf(formatted, sizeof(formatted), "%s", str);
            pfree(str);
            ok = true;
        }
    }
    PG_CATCH();
    {
        FlushErrorState();
        ok = false;
    }
    PG_END_TRY();
    if (!ok) {
        return false;
    }
    out_type_oid = result_oid;
    out_value = formatted;
    return true;
}

bool TryFoldDateIntConst(const char* date_str, int64_t days, bool is_add, std::string& out_value) {
    if (days < std::numeric_limits<int32_t>::min() || days > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    int64_t signed_delta = is_add ? days : -days;
    if (signed_delta < std::numeric_limits<int32_t>::min() || signed_delta > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    char formatted[128];
    formatted[0] = '\0';
    bool ok = false;
    const int32 delta = static_cast<int32>(signed_delta);
    PG_TRY();
    {
        Datum d = DirectFunctionCall1(date_in, CStringGetDatum(const_cast<char*>(date_str)));
        Datum res = DirectFunctionCall2(date_pli, d, Int32GetDatum(delta));
        char* str = DatumGetCString(DirectFunctionCall1(date_out, res));
        if (str != nullptr) {
            std::snprintf(formatted, sizeof(formatted), "%s", str);
            pfree(str);
            ok = true;
        }
    }
    PG_CATCH();
    {
        FlushErrorState();
        ok = false;
    }
    PG_END_TRY();
    if (!ok) {
        return false;
    }
    out_value = formatted;
    return true;
}

bool TryParsePositiveIntConstant(Expression *expr, int &out_value) {
    const auto *constant = dynamic_cast<const BoundConstantExpression *>(expr);
    if (constant == nullptr || constant->is_null) {
        return false;
    }
    char *end = nullptr;
    errno = 0;
    long parsed = std::strtol(constant->value.c_str(), &end, 10);
    if (errno != 0 || end == constant->value.c_str()) {
        return false;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max()) {
        return false;
    }
    out_value = static_cast<int>(parsed);
    return true;
}

const BoundColumnRefExpression *UnwrapPrefixBaseColumn(const Expression *expr) {
    if (expr == nullptr) {
        return nullptr;
    }
    if (const auto *column = dynamic_cast<const BoundColumnRefExpression *>(expr)) {
        return column;
    }
    const auto *func = dynamic_cast<const BoundFunctionExpression *>(expr);
    if (func == nullptr || func->children.size() != 1) {
        return nullptr;
    }
    if (func->function_name != "text" &&
        func->function_name != "varchar" &&
        func->function_name != "bpchar" &&
        func->function_name != "char") {
        return nullptr;
    }
    return UnwrapPrefixBaseColumn(func->children[0].get());
}

bool IsPrefixSliceExpr(const Expression *expr,
                      const BoundColumnRefExpression *&out_base,
                      int &out_len) {
    const auto *func = dynamic_cast<const BoundFunctionExpression *>(expr);
    if (func == nullptr || func->function_name != "prefix_slice" || func->children.size() != 2) {
        return false;
    }
    out_base = UnwrapPrefixBaseColumn(func->children[0].get());
    if (out_base == nullptr) {
        return false;
    }
    return TryParsePositiveIntConstant(func->children[1].get(), out_len);
}

std::unique_ptr<Expression> CloneColumnRef(const BoundColumnRefExpression &column) {
    return std::make_unique<BoundColumnRefExpression>(column.binding, column.table_name, column.column_name);
}

std::unique_ptr<Expression> CloneExpression(const Expression &expr) {
    switch (expr.type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            const auto &column = static_cast<const BoundColumnRefExpression &>(expr);
            return CloneColumnRef(column);
        }
        case ExpressionType::BOUND_CONSTANT: {
            const auto &constant = static_cast<const BoundConstantExpression &>(expr);
            return constant.Clone();
        }
        case ExpressionType::BOUND_FUNCTION: {
            const auto &function = static_cast<const BoundFunctionExpression &>(expr);
            auto copy = std::make_unique<BoundFunctionExpression>(function.function_name, function.op_oid);
            for (const auto &child : function.children) {
                if (child == nullptr) {
                    return nullptr;
                }
                auto child_copy = CloneExpression(*child);
                if (!child_copy) {
                    return nullptr;
                }
                copy->children.push_back(std::move(child_copy));
            }
            return copy;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            const auto &conjunction = static_cast<const BoundConjunctionExpression &>(expr);
            auto copy = std::make_unique<BoundConjunctionExpression>(conjunction.bool_expr_type);
            for (const auto &child : conjunction.children) {
                if (child == nullptr) {
                    return nullptr;
                }
                auto child_copy = CloneExpression(*child);
                if (!child_copy) {
                    return nullptr;
                }
                copy->children.push_back(std::move(child_copy));
            }
            return copy;
        }
        default:
            return nullptr;
    }
}

std::unique_ptr<Expression> BuildPrefixLikePredicate(const BoundColumnRefExpression &column,
                                                     const std::string &prefix) {
    auto like = std::make_unique<BoundFunctionExpression>("~~", InvalidOid);
    like->children.push_back(CloneColumnRef(column));
    like->children.push_back(std::make_unique<BoundConstantExpression>(prefix + "%", false));
    return like;
}

std::unique_ptr<Expression> TryRewriteScalarArrayMembership(bool use_or,
                                                            Oid compare_opno,
                                                            const Expression &lhs,
                                                            const Expression &rhs) {
    if (compare_opno == InvalidOid) {
        return nullptr;
    }
    char *opname = get_opname(compare_opno);
    if (opname == nullptr) {
        return nullptr;
    }

    const BoundColumnRefExpression *base = nullptr;
    int prefix_len = 0;
    const auto *array = dynamic_cast<const BoundFunctionExpression *>(&rhs);
    if (array == nullptr || array->function_name != "array" || array->children.empty()) {
        return nullptr;
    }

    if (use_or && strcmp(opname, "=") == 0 && IsPrefixSliceExpr(&lhs, base, prefix_len)) {
        auto disjunction = std::make_unique<BoundConjunctionExpression>(OR_EXPR);
        for (const auto &child : array->children) {
            const auto *constant = dynamic_cast<const BoundConstantExpression *>(child.get());
            if (constant == nullptr || constant->is_null) {
                return nullptr;
            }
            if (static_cast<int>(constant->value.size()) != prefix_len) {
                return nullptr;
            }
            disjunction->children.push_back(BuildPrefixLikePredicate(*base, constant->value));
        }
        if (disjunction->children.empty()) {
            return nullptr;
        }
        if (disjunction->children.size() == 1) {
            return std::move(disjunction->children[0]);
        }
        return disjunction;
    }

    auto conjunction = std::make_unique<BoundConjunctionExpression>(use_or ? OR_EXPR : AND_EXPR);
    for (const auto &child : array->children) {
        const auto *constant = dynamic_cast<const BoundConstantExpression *>(child.get());
        if (constant == nullptr || constant->is_null) {
            return nullptr;
        }

        auto lhs_copy = CloneExpression(lhs);
        auto rhs_copy = CloneExpression(*constant);
        if (!lhs_copy || !rhs_copy) {
            return nullptr;
        }

        auto compare = std::make_unique<BoundFunctionExpression>(opname, compare_opno);
        compare->children.push_back(std::move(lhs_copy));
        compare->children.push_back(std::move(rhs_copy));
        conjunction->children.push_back(std::move(compare));
    }
    if (conjunction->children.empty()) {
        return nullptr;
    }
    if (conjunction->children.size() == 1) {
        return std::move(conjunction->children[0]);
    }
    return conjunction;
}

bool IsPrefixSliceFunc(const std::string &function_name, ::List *args) {
    if (function_name != "substring" && function_name != "substr") {
        return false;
    }
    if (args == nullptr || list_length(args) != 3) {
        return false;
    }
    ::Node *start_arg = (::Node *) list_nth(args, 1);
    ::Node *len_arg = (::Node *) list_nth(args, 2);
    if (!IsA(start_arg, Const) || !IsA(len_arg, Const)) {
        return false;
    }
    Const *start_const = (Const *) start_arg;
    Const *len_const = (Const *) len_arg;
    if (start_const->constisnull || len_const->constisnull) {
        return false;
    }
    return DatumGetInt32(start_const->constvalue) == 1 && DatumGetInt32(len_const->constvalue) > 0;
}

int MapPGJoinType(::JoinType join_type) {
    switch (join_type) {
        case ::JOIN_INNER:
            return JOIN_INNER;
        case ::JOIN_LEFT:
            return JOIN_LEFT;
        case ::JOIN_FULL:
            return JOIN_FULL;
        case ::JOIN_RIGHT:
            return JOIN_RIGHT;
        case ::JOIN_SEMI:
            return JOIN_SEMI;
        case ::JOIN_ANTI:
            return JOIN_ANTI;
        default:
            throw std::runtime_error("Unsupported PostgreSQL join type");
    }
}

struct ProducedOutput {
	ColumnBinding binding;
	std::string name;
	std::string semantic_key;
	std::string table_name;
	bool has_source_binding = false;
	bool not_null = false;
	ColumnBinding source_binding{TableIndex{0}, ProjectionIndex{0}};
};

std::vector<ColumnBinding> CollectColumnBindings(Expression* expression,
                                                 const std::set<size_t>& allowed_tables);
void CollectColumnBindingsInternal(Expression* expression,
                                   const std::set<size_t>& allowed_tables,
                                   std::vector<ColumnBinding>& bindings,
                                   std::set<std::pair<size_t, size_t>>& seen);

bool IsSupportedWindowFunctionName(const std::string& function_name) {
    return function_name == "row_number" ||
           function_name == "rank" ||
           function_name == "dense_rank" ||
           function_name == "percent_rank" ||
           function_name == "cume_dist" ||
           function_name == "lag" ||
           function_name == "lead" ||
           function_name == "sum" ||
           function_name == "count" ||
           function_name == "avg" ||
           function_name == "min" ||
           function_name == "max";
}

std::string ExpressionSemanticKey(Expression* expression) {
    if (!expression) {
        return "<null>";
    }

    std::stringstream ss;
    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column = static_cast<BoundColumnRefExpression*>(expression);
            ss << "col:" << column->table_name << "." << column->column_name;
            break;
        }
        case ExpressionType::BOUND_CONSTANT: {
            auto* constant = static_cast<BoundConstantExpression*>(expression);
            ss << "const:" << (constant->is_null ? "NULL" : constant->value);
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            ss << "fn:" << function->function_name << "(";
            for (size_t i = 0; i < function->children.size(); ++i) {
                if (i > 0) {
                    ss << ",";
                }
                ss << ExpressionSemanticKey(function->children[i].get());
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            ss << "agg:" << aggregate->function_name
               << (aggregate->is_distinct ? ":distinct(" : ":all(");
            for (size_t i = 0; i < aggregate->children.size(); ++i) {
                if (i > 0) {
                    ss << ",";
                }
                ss << ExpressionSemanticKey(aggregate->children[i].get());
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            ss << "conj:" << conjunction->bool_expr_type << "(";
            for (size_t i = 0; i < conjunction->children.size(); ++i) {
                if (i > 0) {
                    ss << ",";
                }
                ss << ExpressionSemanticKey(conjunction->children[i].get());
            }
            ss << ")";
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            ss << "subquery:" << subquery->sublink_name << "(";
            for (size_t i = 0; i < subquery->children.size(); ++i) {
                if (i > 0) {
                    ss << ",";
                }
                ss << ExpressionSemanticKey(subquery->children[i].get());
            }
            ss << ")";
            break;
        }
        default:
            ss << "opaque";
            break;
    }
    return ss.str();
}

std::string DerivedColumnName(Expression* expression, size_t index) {
    if (!expression) {
        return "col" + std::to_string(index + 1);
    }
    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF:
            return static_cast<BoundColumnRefExpression*>(expression)->column_name;
        case ExpressionType::BOUND_AGGREGATE:
            return static_cast<BoundAggregateExpression*>(expression)->function_name;
        case ExpressionType::BOUND_CONSTANT:
            return "const";
        default:
            return "col" + std::to_string(index + 1);
    }
}

std::string DerivedTableName(Expression* expression, const std::string& fallback) {
	if (expression != nullptr && expression->type == ExpressionType::BOUND_COLUMN_REF) {
		return static_cast<BoundColumnRefExpression*>(expression)->table_name;
	}
	return fallback;
}

ProducedOutput MakeProducedOutput(ColumnBinding binding,
								  std::string table_name,
								  std::string name,
								  Expression* source_expression = nullptr) {
	ProducedOutput output;
	output.binding = binding;
	output.name = std::move(name);
	output.semantic_key = source_expression != nullptr ? ExpressionSemanticKey(source_expression) : std::string();
	output.table_name = std::move(table_name);
	if (source_expression != nullptr && source_expression->type == ExpressionType::BOUND_COLUMN_REF) {
		auto *column = static_cast<BoundColumnRefExpression*>(source_expression);
		output.has_source_binding = true;
		output.source_binding = column->binding;
		output.not_null = column->not_null;
	}
	return output;
}

bool SameBinding(ColumnBinding left, ColumnBinding right) {
	return left.table_index.index == right.table_index.index &&
		   left.column_index.index == right.column_index.index;
}

LogicalOperator* SkipTransparentOperators(LogicalOperator* input);

bool CollectAggrefNodesWalker(::Node *node, void *context) {
    if (node == nullptr) {
        return false;
    }
    if (IsA(node, Aggref)) {
        auto &aggrefs = *static_cast<std::vector<Aggref *> *>(context);
        auto *aggref = reinterpret_cast<Aggref *>(node);
        if (std::find(aggrefs.begin(), aggrefs.end(), aggref) == aggrefs.end()) {
            aggrefs.push_back(aggref);
        }
        return false;
    }
	if (IsA(node, SubLink)) {
		return false;
	}
    return expression_tree_walker(node, CollectAggrefNodesWalker, context);
}

std::vector<Aggref *> CollectQueryAggregates(::Query *pg_query) {
    std::vector<Aggref *> aggrefs;
    if (pg_query == nullptr) {
        return aggrefs;
    }

    ListCell *lc = nullptr;
    foreach(lc, pg_query->targetList) {
        auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
        if (te == nullptr || te->resjunk) {
            continue;
        }
        CollectAggrefNodesWalker(reinterpret_cast<Node *>(te->expr), &aggrefs);
    }
    if (pg_query->havingQual != nullptr) {
        CollectAggrefNodesWalker(pg_query->havingQual, &aggrefs);
    }
    if (pg_query->sortClause != nullptr) {
        foreach(lc, pg_query->sortClause) {
            auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
            auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (tle != nullptr && tle->resjunk) {
                CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
            }
        }
    }
    if (pg_query->windowClause != nullptr) {
        foreach(lc, pg_query->windowClause) {
            auto *wc = reinterpret_cast<WindowClause *>(lfirst(lc));
            if (wc == nullptr) {
                continue;
            }
            ListCell *wlc = nullptr;
            foreach(wlc, wc->partitionClause) {
                auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
                auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
                if (tle != nullptr && tle->resjunk) {
                    CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
                }
            }
            foreach(wlc, wc->orderClause) {
                auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(wlc));
                auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
                if (tle != nullptr && tle->resjunk) {
                    CollectAggrefNodesWalker(reinterpret_cast<Node *>(tle->expr), &aggrefs);
                }
            }
        }
    }
    return aggrefs;
}

static bool CollectGroupingFuncNodesWalker(::Node *node, void *context) {
    if (node == nullptr) {
        return false;
    }
    auto &gfuncs = *static_cast<std::vector<GroupingFunc *> *>(context);
    if (IsA(node, GroupingFunc)) {
        auto *gf = reinterpret_cast<GroupingFunc *>(node);
        if (gf->agglevelsup == 0) {
            gfuncs.push_back(gf);
        }
        return false;
    }
    if (IsA(node, SubLink)) {
        return false;
    }
    return expression_tree_walker(node, CollectGroupingFuncNodesWalker, context);
}

static std::vector<GroupingFunc *> CollectQueryGroupingFuncs(::Query *pg_query) {
    std::vector<GroupingFunc *> gfuncs;
    if (pg_query == nullptr) {
        return gfuncs;
    }
    ListCell *lc = nullptr;
    foreach(lc, pg_query->targetList) {
        auto *te = reinterpret_cast<TargetEntry *>(lfirst(lc));
        if (te != nullptr && te->expr != nullptr) {
            CollectGroupingFuncNodesWalker(reinterpret_cast<Node *>(te->expr), &gfuncs);
        }
    }
    if (pg_query->havingQual != nullptr) {
        CollectGroupingFuncNodesWalker(pg_query->havingQual, &gfuncs);
    }
    return gfuncs;
}

bool TryResolveTargetListBinding(::Query *pg_query,
                                 TargetEntry *target_entry,
                                 LogicalOperator *input,
                                 std::unique_ptr<Expression> &out_expression) {
    if (pg_query == nullptr || target_entry == nullptr || input == nullptr) {
        return false;
    }

    auto *producer = SkipTransparentOperators(input);
    if (producer == nullptr || producer->type != LogicalOperatorType::LOGICAL_PROJECTION) {
        return false;
    }

    auto *projection = static_cast<LogicalProjection *>(producer);
    size_t projected_idx = 0;
    ListCell *lc = nullptr;
    foreach(lc, pg_query->targetList) {
        auto *candidate = reinterpret_cast<TargetEntry *>(lfirst(lc));
        if (candidate == nullptr || candidate->resjunk) {
            continue;
        }
        if (candidate == target_entry) {
            if (projected_idx >= projection->output_names.size()) {
                return false;
            }
            out_expression = std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{projection->table_index, ProjectionIndex{projected_idx}},
                "proj",
                projection->output_names[projected_idx]);
            return true;
        }
        ++projected_idx;
    }
    if (target_entry->resjunk && pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr) {
        std::vector<TargetEntry *> seen_junk;
        foreach(lc, pg_query->sortClause) {
            auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
            auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (tle == nullptr || !tle->resjunk) {
                continue;
            }
            bool dup = false;
            for (TargetEntry *prev : seen_junk) {
                if (prev == tle) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            const size_t idx = projected_idx + seen_junk.size();
            seen_junk.push_back(tle);
            if (tle == target_entry && idx < projection->output_names.size()) {
                out_expression = std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{projection->table_index, ProjectionIndex{idx}},
                    "proj",
                    projection->output_names[idx]);
                return true;
            }
        }
    }
    return false;
}

LogicalOperator* SkipTransparentOperators(LogicalOperator* input) {
    while (input && (
               (input->type == LogicalOperatorType::LOGICAL_FILTER && input->children.size() == 1) ||
               (input->type == LogicalOperatorType::LOGICAL_DISTINCT && input->children.size() == 1) ||
               (input->type == LogicalOperatorType::LOGICAL_ORDER && input->children.size() == 1) ||
               (input->type == LogicalOperatorType::LOGICAL_LIMIT && input->children.size() == 1))) {
        input = input->children[0].get();
    }
    return input;
}

std::vector<ProducedOutput> CollectProducedOutputs(LogicalOperator* input) {
    std::vector<ProducedOutput> outputs;
    input = SkipTransparentOperators(input);
    if (!input) {
        return outputs;
    }

    switch (input->type) {
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(input);
            for (size_t idx = 0; idx < projection->expressions.size(); ++idx) {
				auto* source = projection->expressions[idx].get();
				std::string name = idx < projection->output_names.size()
					? projection->output_names[idx]
					: "col" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
                    ColumnBinding{projection->table_index, ProjectionIndex{idx}},
					DerivedTableName(source, "proj"),
					std::move(name),
					source));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(input);
            for (size_t idx = 0; idx < aggregate->groups.size(); ++idx) {
				auto* source = aggregate->groups[idx].get();
				std::string name = idx < aggregate->group_names.size()
					? aggregate->group_names[idx]
					: "group" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
                    ColumnBinding{aggregate->group_index, ProjectionIndex{idx}},
					DerivedTableName(source, "group"),
					std::move(name),
					source));
            }
            for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
				auto* source = aggregate->expressions[idx].get();
				std::string name = idx < aggregate->aggregate_names.size()
					? aggregate->aggregate_names[idx]
					: "agg" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
                    ColumnBinding{aggregate->aggregate_index, ProjectionIndex{idx}},
					"agg",
					std::move(name),
					source));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            auto* setop = static_cast<LogicalSetOperation*>(input);
            for (size_t idx = 0; idx < setop->output_names.size(); ++idx) {
                auto out = MakeProducedOutput(
                    ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                    "setop",
                    setop->output_names[idx]);
                if (idx < setop->output_semantic_keys.size() && !setop->output_semantic_keys[idx].empty()) {
                    out.semantic_key = setop->output_semantic_keys[idx];
                }
                outputs.push_back(std::move(out));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* delim_get = static_cast<LogicalDelimGet*>(input);
            for (size_t idx = 0; idx < delim_get->correlated_columns.size(); ++idx) {
				std::string name = idx < delim_get->output_names.size()
					? delim_get->output_names[idx]
					: "delim" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
                    ColumnBinding{delim_get->table_index, ProjectionIndex{idx}},
					"delim",
					std::move(name)));
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            if (input->children.size() == 2) {
                return CollectProducedOutputs(input->children[1].get());
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            auto* cte_ref = static_cast<LogicalCTERef*>(input);
            for (size_t idx = 0; idx < cte_ref->output_names.size(); ++idx) {
                outputs.push_back(MakeProducedOutput(
                    ColumnBinding{cte_ref->table_index, ProjectionIndex{idx}},
                    cte_ref->cte_name.empty() ? "cte" : cte_ref->cte_name,
                    cte_ref->output_names[idx]));
            }
            break;
        }
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			auto* join = dynamic_cast<LogicalComparisonJoin*>(input);
			const bool left_only_output = (join != nullptr) &&
				(join->join_type == JOIN_MARK || join->join_type == JOIN_SEMI || join->join_type == JOIN_ANTI);
			for (size_t child_idx = 0; child_idx < input->children.size(); ++child_idx) {
				if (left_only_output && child_idx > 0) {
					continue;
				}
				auto child_outputs = CollectProducedOutputs(input->children[child_idx].get());
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			if (join != nullptr && join->has_mark_index) {
				outputs.push_back(MakeProducedOutput(
					ColumnBinding{join->mark_index, ProjectionIndex{0}},
					"subquery",
					"mark"));
			}
			break;
		}
        case LogicalOperatorType::LOGICAL_GET: {
            break;
        }
        default:
            break;
    }

    return outputs;
}

void CollectCorrelatedColumnsFromPlan(LogicalOperator* op,
                                      const std::set<size_t>& allowed_tables,
                                      std::vector<ColumnBinding>& bindings,
                                      std::set<std::pair<size_t, size_t>>& seen) {
    if (!op) {
        return;
    }

    auto collect_expression_list = [&](std::vector<std::unique_ptr<Expression>>& expressions) {
        for (auto& expression : expressions) {
            auto expr_bindings = CollectColumnBindings(expression.get(), allowed_tables);
            for (const auto& binding : expr_bindings) {
                auto key = std::make_pair(binding.table_index.index, binding.column_index.index);
                if (seen.insert(key).second) {
                    bindings.push_back(binding);
                }
            }
        }
    };

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_FILTER:
            collect_expression_list(static_cast<LogicalFilter*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_PROJECTION:
            collect_expression_list(static_cast<LogicalProjection*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            collect_expression_list(aggregate->groups);
            collect_expression_list(aggregate->expressions);
            break;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION:
            break;
        case LogicalOperatorType::LOGICAL_DISTINCT:
            collect_expression_list(static_cast<LogicalDistinct*>(op)->expressions);
            break;
        case LogicalOperatorType::LOGICAL_ORDER: {
            auto* order = static_cast<LogicalOrder*>(op);
            for (auto& entry : order->orders) {
                CollectColumnBindingsInternal(entry.expression.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* window = static_cast<LogicalWindow*>(op);
            collect_expression_list(window->partitions);
            for (auto& entry : window->orders) {
                CollectColumnBindingsInternal(entry.expression.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        case LogicalOperatorType::LOGICAL_LIMIT: {
            auto* limit = static_cast<LogicalLimit*>(op);
            CollectColumnBindingsInternal(limit->limit_count.get(), allowed_tables, bindings, seen);
            CollectColumnBindingsInternal(limit->limit_offset.get(), allowed_tables, bindings, seen);
            break;
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN: {
            auto* join = static_cast<LogicalComparisonJoin*>(op);
            collect_expression_list(join->conditions);
            break;
        }
        default:
            break;
    }

    for (auto& child : op->children) {
        CollectCorrelatedColumnsFromPlan(child.get(), allowed_tables, bindings, seen);
    }
}

std::vector<ColumnBinding> CollectCorrelatedColumnsFromPlan(LogicalOperator* op,
                                                            const std::set<size_t>& allowed_tables) {
    std::vector<ColumnBinding> bindings;
    std::set<std::pair<size_t, size_t>> seen;
    CollectCorrelatedColumnsFromPlan(op, allowed_tables, bindings, seen);
    return bindings;
}

std::string SubLinkName(int sublink_type) {
    switch (sublink_type) {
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

std::vector<ProducedOutput> ProducedOutputsFromProjection(LogicalProjection* projection) {
    std::vector<ProducedOutput> outputs;
    for (size_t idx = 0; idx < projection->expressions.size(); ++idx) {
        outputs.push_back({
            ColumnBinding{projection->table_index, ProjectionIndex{idx}},
            idx < projection->output_names.size() ? projection->output_names[idx] : "col" + std::to_string(idx + 1)
        });
    }
    return outputs;
}

std::vector<ProducedOutput> ProducedOutputsFromAggregate(LogicalAggregate* aggregate) {
    std::vector<ProducedOutput> outputs;
    for (size_t idx = 0; idx < aggregate->groups.size(); ++idx) {
        outputs.push_back({
            ColumnBinding{aggregate->group_index, ProjectionIndex{idx}},
            idx < aggregate->group_names.size() ? aggregate->group_names[idx] : "group" + std::to_string(idx + 1)
        });
    }
    for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
        outputs.push_back({
            ColumnBinding{aggregate->aggregate_index, ProjectionIndex{idx}},
            idx < aggregate->aggregate_names.size() ? aggregate->aggregate_names[idx] : "agg" + std::to_string(idx + 1)
        });
    }
    return outputs;
}

std::vector<ProducedOutput> ProducedOutputsFromWindow(LogicalWindow* window) {
    std::vector<ProducedOutput> outputs;
    for (size_t idx = 0; idx < window->function_names.size(); ++idx) {
        outputs.push_back({
            ColumnBinding{window->table_index, ProjectionIndex{idx}},
            idx < window->output_names.size() ? window->output_names[idx] : "window" + std::to_string(idx + 1)
        });
    }
    return outputs;
}

WindowClause* FindWindowClause(::Query* pg_query, Index winref) {
    if (!pg_query) {
        return nullptr;
    }

    ListCell* lc;
    foreach(lc, pg_query->windowClause) {
        auto* window_clause = (WindowClause*)lfirst(lc);
        if (window_clause->winref == winref) {
            return window_clause;
        }
    }
    return nullptr;
}

void CollectColumnBindingsInternal(Expression* expression,
                                   const std::set<size_t>& allowed_tables,
                                   std::vector<ColumnBinding>& bindings,
                                   std::set<std::pair<size_t, size_t>>& seen) {
    if (!expression) {
        return;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* column = static_cast<BoundColumnRefExpression*>(expression);
            if (allowed_tables.empty() || allowed_tables.find(column->binding.table_index.index) != allowed_tables.end()) {
                auto key = std::make_pair(column->binding.table_index.index, column->binding.column_index.index);
                if (seen.insert(key).second) {
                    bindings.push_back(column->binding);
                }
            }
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            for (auto& child : function->children) {
                CollectColumnBindingsInternal(child.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            for (auto& child : aggregate->children) {
                CollectColumnBindingsInternal(child.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& child : conjunction->children) {
                CollectColumnBindingsInternal(child.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            for (auto& child : subquery->children) {
                CollectColumnBindingsInternal(child.get(), allowed_tables, bindings, seen);
            }
            break;
        }
        default:
            break;
    }
}

std::vector<ColumnBinding> CollectColumnBindings(Expression* expression, const std::set<size_t>& allowed_tables) {
    std::vector<ColumnBinding> bindings;
    std::set<std::pair<size_t, size_t>> seen;
    CollectColumnBindingsInternal(expression, allowed_tables, bindings, seen);
    return bindings;
}

void CollectOutputTables(LogicalOperator* op, std::set<size_t>& table_indexes) {
    if (!op) {
        return;
    }

    switch (op->type) {
        case LogicalOperatorType::LOGICAL_GET: {
            auto* get = static_cast<LogicalGet*>(op);
            table_indexes.insert(get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_PROJECTION: {
            auto* projection = static_cast<LogicalProjection*>(op);
            table_indexes.insert(projection->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            auto* aggregate = static_cast<LogicalAggregate*>(op);
            table_indexes.insert(aggregate->group_index.index);
            table_indexes.insert(aggregate->aggregate_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            auto* setop = static_cast<LogicalSetOperation*>(op);
            table_indexes.insert(setop->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_WINDOW: {
            auto* window = static_cast<LogicalWindow*>(op);
            table_indexes.insert(window->table_index.index);
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DISTINCT:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_LIMIT: {
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET: {
            auto* delim_get = static_cast<LogicalDelimGet*>(op);
            table_indexes.insert(delim_get->table_index.index);
            break;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            if (op->children.size() == 2) {
                CollectOutputTables(op->children[1].get(), table_indexes);
            }
            return;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF: {
            auto* cte_ref = static_cast<LogicalCTERef*>(op);
            table_indexes.insert(cte_ref->table_index.index);
            break;
        }
        default:
            for (auto& child : op->children) {
                CollectOutputTables(child.get(), table_indexes);
            }
            break;
    }
}

bool PromoteScalarSubqueryExpression(std::unique_ptr<Expression>& expression,
                                     std::unique_ptr<LogicalOperator>& plan,
                                     YaapAdapter& adapter);
std::unique_ptr<LogicalOperator> BuildDependentJoin(YaapAdapter& adapter,
                                                    std::unique_ptr<LogicalOperator> left,
                                                    BoundSubqueryExpression* subquery,
                                                    bool negated);

bool PromoteScalarSubqueryExpression(std::unique_ptr<Expression>& expression,
                                     std::unique_ptr<LogicalOperator>& plan,
                                     YaapAdapter& adapter) {
    if (!expression) {
        return false;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression.get());
            bool promoted = false;
            for (auto& child : function->children) {
                promoted = PromoteScalarSubqueryExpression(child, plan, adapter) || promoted;
            }
            return promoted;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression.get());
            bool promoted = false;
            for (auto& child : aggregate->children) {
                promoted = PromoteScalarSubqueryExpression(child, plan, adapter) || promoted;
            }
            return promoted;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression.get());
            bool promoted = false;
            for (auto& child : conjunction->children) {
                promoted = PromoteScalarSubqueryExpression(child, plan, adapter) || promoted;
            }
            return promoted;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression.get());
            if (!subquery->subquery_plan) {
                return false;
            }
            if (subquery->sublink_type == 0 || subquery->sublink_type == 2 || subquery->sublink_type == 6) {
                auto join_plan = BuildDependentJoin(adapter, std::move(plan), subquery, false);
                auto* join = static_cast<LogicalComparisonJoin*>(join_plan.get());
                if (!join->has_mark_index) {
                    return false;
                }
                expression = std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{join->mark_index, ProjectionIndex{0}},
                    "subquery",
                    "mark");
                plan = std::move(join_plan);
                return true;
            }
            if (subquery->sublink_type != 3 && subquery->sublink_type != 4 && subquery->sublink_type != 5) {
                return false;
            }

            auto outputs = CollectProducedOutputs(subquery->subquery_plan.get());
            if (outputs.size() != 1) {
                return false;
            }

            auto subquery_plan = std::move(subquery->subquery_plan);
            auto output = outputs.front();
            expression = std::make_unique<BoundColumnRefExpression>(
                output.binding,
                "subquery",
                output.name);

            if (!plan) {
                plan = std::move(subquery_plan);
                return true;
            }

            auto join = std::make_unique<LogicalDependentJoin>(JOIN_SINGLE);
            join->dependent = true;
            join->children.push_back(std::move(plan));
            join->children.push_back(std::move(subquery_plan));
            join->estimated_cardinality = join->children[0]->estimated_cardinality;
            std::set<size_t> left_tables;
            CollectOutputTables(join->children[0].get(), left_tables);
            join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
            if (!join->correlated_columns.empty()) {
                join->perform_delim = true;
            } else {
                join->dependent = false;
                join->perform_delim = false;
                join->any_join = false;
                join->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
            }
            plan = std::move(join);
            return true;
        }
        default:
            return false;
    }
}

bool IsNotConjunction(Expression* expression) {
    if (!expression || expression->type != ExpressionType::BOUND_CONJUNCTION) {
        return false;
    }
    auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
    return conjunction->bool_expr_type == 2 && conjunction->children.size() == 1;
}

BoundSubqueryExpression* ExtractTopLevelSubquery(Expression* expression) {
    if (!expression) {
        return nullptr;
    }
    if (expression->type == ExpressionType::BOUND_SUBQUERY) {
        return static_cast<BoundSubqueryExpression*>(expression);
    }
    if (IsNotConjunction(expression)) {
        auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
        if (conjunction->children[0] && conjunction->children[0]->type == ExpressionType::BOUND_SUBQUERY) {
            return static_cast<BoundSubqueryExpression*>(conjunction->children[0].get());
        }
    }
    return nullptr;
}

std::unique_ptr<Expression> RewriteSubqueryParams(std::unique_ptr<Expression> expression,
                                                  const std::vector<ProducedOutput>& outputs,
                                                  size_t& output_index) {
    if (!expression) {
        return nullptr;
    }

    switch (expression->type) {
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression.get());
            for (auto& child : function->children) {
                child = RewriteSubqueryParams(std::move(child), outputs, output_index);
            }
            return expression;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression.get());
            for (auto& child : aggregate->children) {
                child = RewriteSubqueryParams(std::move(child), outputs, output_index);
            }
            return expression;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression.get());
            for (auto& child : conjunction->children) {
                child = RewriteSubqueryParams(std::move(child), outputs, output_index);
            }
            return expression;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression.get());
            for (auto& child : subquery->children) {
                child = RewriteSubqueryParams(std::move(child), outputs, output_index);
            }
            return expression;
        }
        case ExpressionType::BOUND_CONSTANT: {
            auto* constant = static_cast<BoundConstantExpression*>(expression.get());
            if (!constant->is_null &&
                constant->value.rfind("param$", 0) == 0 &&
                output_index < outputs.size()) {
                auto& output = outputs[output_index++];
                return std::make_unique<BoundColumnRefExpression>(
                    output.binding,
                    "subquery",
                    output.name);
            }
            return expression;
        }
        default:
            return expression;
    }
}

std::unique_ptr<Expression> TryRewriteToProducedOutput(LogicalOperator* input,
													   Expression* expression,
													   const std::string& fingerprint) {
	if (input == nullptr || expression == nullptr) {
		return nullptr;
	}

	auto outputs = CollectProducedOutputs(input);
	auto find_unique = [&](auto predicate) -> const ProducedOutput* {
		const ProducedOutput* matched_output = nullptr;
		for (const auto& output : outputs) {
			if (!predicate(output)) {
				continue;
			}
			if (matched_output != nullptr) {
				return nullptr;
			}
			matched_output = &output;
		}
		return matched_output;
	};

	const ProducedOutput* matched_output = nullptr;
	if (expression->type == ExpressionType::BOUND_COLUMN_REF) {
		auto* column = static_cast<BoundColumnRefExpression*>(expression);
		matched_output = find_unique([&](const ProducedOutput& output) {
			return SameBinding(output.binding, column->binding);
		});
		if (matched_output == nullptr) {
			matched_output = find_unique([&](const ProducedOutput& output) {
				return output.has_source_binding && SameBinding(output.source_binding, column->binding);
			});
		}
	}
	if (matched_output == nullptr) {
		matched_output = find_unique([&](const ProducedOutput& output) {
			return !output.semantic_key.empty() && output.semantic_key == fingerprint;
		});
	}

	if (matched_output == nullptr) {
		return nullptr;
	}

	auto result = std::make_unique<BoundColumnRefExpression>(
		matched_output->binding,
		matched_output->table_name.empty() ? "output" : matched_output->table_name,
		matched_output->name);
	result->not_null = matched_output->not_null;
	return result;
}

std::unique_ptr<LogicalOperator> BuildDependentJoin(YaapAdapter& adapter,
                                                    std::unique_ptr<LogicalOperator> left,
                                                    BoundSubqueryExpression* subquery,
                                                    bool negated) {
    if (!subquery || !subquery->subquery_plan) {
        throw std::runtime_error("Unsupported subquery predicate");
    }

    std::unique_ptr<LogicalOperator> right = std::move(subquery->subquery_plan);
    int join_type = JOIN_SEMI;
    if (subquery->sublink_name == "EXISTS") {
        join_type = JOIN_MARK;
    } else if (subquery->sublink_name == "ANY" || subquery->sublink_name == "ARRAY") {
        join_type = JOIN_MARK;
    } else if (subquery->sublink_name == "ALL") {
        join_type = negated ? JOIN_SEMI : JOIN_ANTI;
    } else if (subquery->sublink_name == "ROWCOMPARE" || subquery->sublink_name == "EXPR" ||
               subquery->sublink_name == "MULTIEXPR") {
        join_type = JOIN_SINGLE;
    }

    auto join = std::make_unique<LogicalDependentJoin>(join_type);
    join->dependent = true;
    join->invert_result = negated;
    /* NOT IN is a null-aware anti condition.  Unlike NOT EXISTS, it cannot
     * generally be represented by a plain ANTI join. */
    join->null_aware_mark = false;
    if (join_type == JOIN_MARK) {
        join->mark_index = adapter.GenerateTableIndex();
        join->has_mark_index = true;
    }
    join->children.push_back(std::move(left));
    join->children.push_back(std::move(right));

    if (!subquery->children.empty()) {
        auto outputs = CollectProducedOutputs(join->children[1].get());
        if (!outputs.empty()) {
            size_t output_index = 0;
            auto condition = RewriteSubqueryParams(std::move(subquery->children[0]), outputs, output_index);
            if (condition) {
                join->conditions.push_back(std::move(condition));
            }
        }
    }

	if (subquery->sublink_name == "ANY" && negated) {
		bool has_equality = false;
		bool keys_proven_not_null = true;
		for (const auto &condition : join->conditions) {
			if (!condition || condition->type != ExpressionType::BOUND_FUNCTION)
				continue;
			auto *function = static_cast<BoundFunctionExpression *>(condition.get());
			if (function->function_name != "=" || function->children.size() != 2 ||
				function->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
				function->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
				continue;
			has_equality = true;
			keys_proven_not_null = keys_proven_not_null &&
				static_cast<BoundColumnRefExpression *>(function->children[0].get())->not_null &&
				static_cast<BoundColumnRefExpression *>(function->children[1].get())->not_null;
		}
		join->null_aware_mark = !has_equality || !keys_proven_not_null;
	}

    if (!join->children.empty()) {
        join->estimated_cardinality = join->children[0]->estimated_cardinality;
    }

    std::set<size_t> left_tables;
    CollectOutputTables(join->children[0].get(), left_tables);
    join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
    if (!join->correlated_columns.empty()) {
        join->perform_delim = true;
        join->any_join = (join_type == JOIN_MARK);
    } else {
        join->dependent = false;
        join->perform_delim = false;
        join->any_join = false;
        join->type = LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
    }

    return join;
}

std::unique_ptr<Expression> RewriteToProducedBinding(LogicalOperator* input, std::unique_ptr<Expression> expression) {
    if (!input || !expression) {
        return expression;
    }

    LogicalOperator* eff_input = SkipTransparentOperators(input);
    while (eff_input && eff_input->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
           eff_input->children.size() == 2 && eff_input->children[1] != nullptr) {
        eff_input = SkipTransparentOperators(eff_input->children[1].get());
    }
    {
        auto raw_fp = ExpressionSemanticKey(expression.get());
        if (eff_input->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
            auto* setop = static_cast<LogicalSetOperation*>(eff_input);
            for (size_t idx = 0; idx < setop->output_semantic_keys.size() && idx < setop->output_names.size(); ++idx) {
                if (!setop->output_semantic_keys[idx].empty() && setop->output_semantic_keys[idx] == raw_fp) {
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                        "setop",
                        setop->output_names[idx]);
                }
            }
        } else if (eff_input->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            auto* aggregate = static_cast<LogicalAggregate*>(eff_input);
            for (size_t idx = 0; idx < aggregate->groups.size(); ++idx) {
                if (ExpressionSemanticKey(aggregate->groups[idx].get()) == raw_fp ||
                    (idx < aggregate->raw_group_keys.size() && aggregate->raw_group_keys[idx] == raw_fp)) {
                    auto* source = aggregate->groups[idx].get();
                    auto* source_ref = (source != nullptr && source->type == ExpressionType::BOUND_COLUMN_REF)
                        ? static_cast<BoundColumnRefExpression*>(source)
                        : nullptr;
                    std::string table_name = source_ref ? source_ref->table_name : "group";
                    std::string column_name = idx < aggregate->group_names.size()
                        ? aggregate->group_names[idx]
                        : (source_ref ? source_ref->column_name : DerivedColumnName(source, idx));
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{aggregate->group_index, ProjectionIndex{idx}},
                        table_name,
                        column_name);
                }
            }
            for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
                if (ExpressionSemanticKey(aggregate->expressions[idx].get()) == raw_fp ||
                    (idx < aggregate->raw_aggregate_keys.size() && aggregate->raw_aggregate_keys[idx] == raw_fp)) {
                    auto* source = aggregate->expressions[idx].get();
                    std::string table_name = "agg";
                    std::string column_name = idx < aggregate->aggregate_names.size()
                        ? aggregate->aggregate_names[idx]
                        : DerivedColumnName(source, idx);
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{aggregate->aggregate_index, ProjectionIndex{idx}},
                        table_name,
                        column_name);
                }
            }
        } else if (eff_input->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            auto* projection = static_cast<LogicalProjection*>(eff_input);
            for (size_t idx = 0; idx < projection->expressions.size(); ++idx) {
                if (ExpressionSemanticKey(projection->expressions[idx].get()) == raw_fp) {
                    auto* source = projection->expressions[idx].get();
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{projection->table_index, ProjectionIndex{idx}},
                        "proj",
                        idx < projection->output_names.size() ? projection->output_names[idx] : DerivedColumnName(source, idx));
                }
            }
        }
    }

    if (expression->type == ExpressionType::BOUND_FUNCTION) {
        auto* function = static_cast<BoundFunctionExpression*>(expression.get());
        for (auto& child : function->children) {
            child = RewriteToProducedBinding(input, std::move(child));
        }
    } else if (expression->type == ExpressionType::BOUND_AGGREGATE) {
        auto* aggregate = static_cast<BoundAggregateExpression*>(expression.get());
        for (auto& child : aggregate->children) {
            child = RewriteToProducedBinding(input, std::move(child));
        }
    } else if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
        auto* conjunction = static_cast<BoundConjunctionExpression*>(expression.get());
        for (auto& child : conjunction->children) {
            child = RewriteToProducedBinding(input, std::move(child));
        }
    } else if (expression->type == ExpressionType::BOUND_SUBQUERY) {
        auto* subquery = static_cast<BoundSubqueryExpression*>(expression.get());
        for (auto& child : subquery->children) {
            child = RewriteToProducedBinding(input, std::move(child));
        }
    }

    input = SkipTransparentOperators(input);

    auto fingerprint = ExpressionSemanticKey(expression.get());

    if (input->type == LogicalOperatorType::LOGICAL_PROJECTION) {
        auto* projection = static_cast<LogicalProjection*>(input);
        for (size_t idx = 0; idx < projection->expressions.size(); ++idx) {
            if (ExpressionSemanticKey(projection->expressions[idx].get()) == fingerprint) {
                auto* source = projection->expressions[idx].get();
                return std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{projection->table_index, ProjectionIndex{idx}},
                    "proj",
                    idx < projection->output_names.size() ? projection->output_names[idx] : DerivedColumnName(source, idx));
            }
        }
    }

    if (input->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
        auto* aggregate = static_cast<LogicalAggregate*>(input);
        for (size_t idx = 0; idx < aggregate->groups.size(); ++idx) {
            if (ExpressionSemanticKey(aggregate->groups[idx].get()) == fingerprint ||
                (idx < aggregate->raw_group_keys.size() && aggregate->raw_group_keys[idx] == fingerprint)) {
                auto* source = aggregate->groups[idx].get();
                auto* source_ref = (source != nullptr && source->type == ExpressionType::BOUND_COLUMN_REF)
                    ? static_cast<BoundColumnRefExpression*>(source)
                    : nullptr;
                std::string table_name = source_ref ? source_ref->table_name : "group";
                std::string column_name = idx < aggregate->group_names.size()
                    ? aggregate->group_names[idx]
                    : (source_ref ? source_ref->column_name : DerivedColumnName(source, idx));
                return std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{aggregate->group_index, ProjectionIndex{idx}},
                    table_name,
                    column_name);
            }
        }
        for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx) {
            if (ExpressionSemanticKey(aggregate->expressions[idx].get()) == fingerprint ||
                (idx < aggregate->raw_aggregate_keys.size() && aggregate->raw_aggregate_keys[idx] == fingerprint)) {
                auto* source = aggregate->expressions[idx].get();
                std::string table_name = "agg";
                std::string column_name = idx < aggregate->aggregate_names.size()
                    ? aggregate->aggregate_names[idx]
                    : DerivedColumnName(source, idx);
                return std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{aggregate->aggregate_index, ProjectionIndex{idx}},
                    table_name,
                    column_name);
            }
        }
    }

    if (input->type == LogicalOperatorType::LOGICAL_WINDOW) {
        auto* window = static_cast<LogicalWindow*>(input);
        if (expression->type == ExpressionType::BOUND_FUNCTION) {
            auto* function = static_cast<BoundFunctionExpression*>(expression.get());
            for (size_t idx = 0; idx < window->function_names.size(); ++idx) {
                const bool winref_ok = (window->winref == 0 || function->winref == 0 || function->winref == window->winref);
                if (!winref_ok || window->function_names[idx] != function->function_name) {
                    continue;
                }
                bool args_match = false;
                if (idx < window->window_exprs.size()) {
                    const auto& wexpr = window->window_exprs[idx];
                    if (wexpr.args.size() == function->children.size()) {
                        args_match = true;
                        for (size_t a = 0; a < wexpr.args.size(); ++a) {
                            if (ExpressionSemanticKey(wexpr.args[a].get()) !=
                                ExpressionSemanticKey(function->children[a].get())) {
                                args_match = false;
                                break;
                            }
                        }
                    }
                } else {
                    args_match = function->children.empty();
                }
                if (args_match) {
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{window->table_index, ProjectionIndex{idx}},
                        "window",
                        idx < window->output_names.size() ? window->output_names[idx] : "window" + std::to_string(idx + 1));
                }
            }
        }
        if (window->children.size() == 1 && window->children[0] != nullptr) {
            return RewriteToProducedBinding(window->children[0].get(), std::move(expression));
        }
    }

    if (input->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
        input->children.size() == 2 && input->children[1] != nullptr) {
        return RewriteToProducedBinding(input->children[1].get(), std::move(expression));
    }

    if (input->type == LogicalOperatorType::LOGICAL_DISTINCT && input->children.size() == 1 &&
        input->children[0] != nullptr) {
        return RewriteToProducedBinding(input->children[0].get(), std::move(expression));
    }

    if (input->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
        auto* setop = static_cast<LogicalSetOperation*>(input);
        if (input->children.size() == 2) {
            if (input->children[0] &&
                (input->children[0]->type == LogicalOperatorType::LOGICAL_SET_OPERATION ||
                 input->children[0]->type == LogicalOperatorType::LOGICAL_DISTINCT)) {
                expression = RewriteToProducedBinding(input->children[0].get(), std::move(expression));
                fingerprint = ExpressionSemanticKey(expression.get());
            }
            if (input->children[1] &&
                (input->children[1]->type == LogicalOperatorType::LOGICAL_SET_OPERATION ||
                 input->children[1]->type == LogicalOperatorType::LOGICAL_DISTINCT)) {
                expression = RewriteToProducedBinding(input->children[1].get(), std::move(expression));
                fingerprint = ExpressionSemanticKey(expression.get());
            }
            auto left_outputs = CollectProducedOutputs(input->children[0].get());
            auto right_outputs = CollectProducedOutputs(input->children[1].get());
            if (expression->type == ExpressionType::BOUND_COLUMN_REF) {
                auto* column = static_cast<BoundColumnRefExpression*>(expression.get());
                for (size_t idx = 0; idx < setop->output_names.size(); ++idx) {
                    bool matches_left = idx < left_outputs.size() &&
                        left_outputs[idx].binding.table_index.index == column->binding.table_index.index &&
                        left_outputs[idx].binding.column_index.index == column->binding.column_index.index;
                    bool matches_right = idx < right_outputs.size() &&
                        right_outputs[idx].binding.table_index.index == column->binding.table_index.index &&
                        right_outputs[idx].binding.column_index.index == column->binding.column_index.index;
                    if (matches_left || matches_right) {
                        return std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                            "setop",
                            setop->output_names[idx]);
                    }
                }
            }
            for (size_t idx = 0; idx < left_outputs.size() && idx < setop->output_names.size(); ++idx) {
                auto left_expr = std::make_unique<BoundColumnRefExpression>(
                    left_outputs[idx].binding,
                    "setop_child",
                    left_outputs[idx].name);
                if (ExpressionSemanticKey(left_expr.get()) == fingerprint) {
                    return std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                        "setop",
                        setop->output_names[idx]);
                }
                if (idx < right_outputs.size()) {
                    auto right_expr = std::make_unique<BoundColumnRefExpression>(
                        right_outputs[idx].binding,
                        "setop_child",
                        right_outputs[idx].name);
                    if (ExpressionSemanticKey(right_expr.get()) == fingerprint) {
                        return std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                            "setop",
                            setop->output_names[idx]);
                    }
                }
            }
        }
    }

	if (auto produced = TryRewriteToProducedOutput(input, expression.get(), fingerprint)) {
		return produced;
	}

    return expression;
}

} // namespace

YaapAdapter::YaapAdapter(YaapAdapter* parent)
    : parent_(parent) {}

::RangeTblEntry* YaapAdapter::GetRte(int rtindex) {
    if (rtindex <= 0 || rtable_ == nullptr || rtindex > list_length(rtable_)) {
        throw std::runtime_error("Var references invalid range table index");
    }
    return (::RangeTblEntry*)list_nth(rtable_, rtindex - 1);
}

::RangeTblEntry* YaapAdapter::GetRte(::Var* var) {
    if (!var) {
        throw std::runtime_error("Null Var in GetRte");
    }
    if (var->varlevelsup == 0) {
        return GetRte(var->varno);
    }
    if (!parent_) {
        throw std::runtime_error("Outer query reference without parent adapter");
    }
    Var outer = *var;
    outer.varlevelsup -= 1;
    return parent_->GetRte(&outer);
}

std::string YaapAdapter::GetRteName(int rtindex) {
    RangeTblEntry* rte = GetRte(rtindex);
    if (rte->eref && rte->eref->aliasname) {
        return rte->eref->aliasname;
    }
    return "rt" + std::to_string(rtindex);
}

std::string YaapAdapter::GetRteName(::Var* var) {
    RangeTblEntry* rte = GetRte(var);
    if (rte->eref && rte->eref->aliasname) {
        return rte->eref->aliasname;
    }
    return "rt" + std::to_string(var->varno);
}

std::string YaapAdapter::GetColumnName(::Var* var) {
    if (var->varattno <= 0) {
        return "ctid";
    }

    RangeTblEntry* rte = GetRte(var);
    if (rte->eref && rte->eref->colnames && var->varattno <= list_length(rte->eref->colnames)) {
        Node* column_name = (Node*)list_nth(rte->eref->colnames, var->varattno - 1);
        if (column_name != nullptr) {
            return strVal(column_name);
        }
    }

    return "col" + std::to_string(var->varattno);
}

TableIndex YaapAdapter::GenerateTableIndex() {
    return TableIndex{next_table_index_++};
}

ColumnBinding YaapAdapter::BindBaseColumn(::Var* var) {
    PGBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
    for (const auto& entry : pg_bindings_) {
        const auto& existing_key = entry.first;
        if (existing_key.varlevelsup == key.varlevelsup &&
            existing_key.varno == key.varno &&
            existing_key.varattno == key.varattno) {
            return entry.second;
        }
    }

    if (var->varlevelsup > 0 && parent_) {
        Var outer = *var;
        outer.varlevelsup -= 1;
        return parent_->BindBaseColumn(&outer);
    }

    throw std::runtime_error("Var references a range table entry before it is bound");
}

ColumnBinding YaapAdapter::GetBaseColumnBinding(::Var* var) {
    return BindBaseColumn(var);
}

size_t YaapAdapter::EstimateBaseCardinality(::RangeTblEntry* rte) {
    if (rte->rtekind != RTE_RELATION || !OidIsValid(rte->relid)) {
        return 0;
    }

    Relation rel = relation_open(rte->relid, NoLock);
    if (rel == nullptr) {
        return 0;
    }

    BlockNumber pages = 0;
    double reltuples = 0;
    double allvisfrac = 0;
    estimate_rel_size(rel, nullptr, &pages, &reltuples, &allvisfrac);
    relation_close(rel, NoLock);

    if (reltuples <= 0) {
        return 0;
    }
    return std::max<size_t>(1, static_cast<size_t>(std::ceil(reltuples)));
}

void YaapAdapter::RegisterOutputBindings(int rtindex, ::RangeTblEntry* rte, LogicalOperator* plan) {
    if (!rte || !plan) {
        return;
    }

    auto outputs = CollectProducedOutputs(plan);
    if (outputs.empty()) {
        if (plan->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            outputs = ProducedOutputsFromProjection(static_cast<LogicalProjection*>(SkipTransparentOperators(plan)));
        } else if (plan->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
            outputs = ProducedOutputsFromAggregate(static_cast<LogicalAggregate*>(SkipTransparentOperators(plan)));
        } else if (plan->type == LogicalOperatorType::LOGICAL_WINDOW) {
            outputs = ProducedOutputsFromWindow(static_cast<LogicalWindow*>(SkipTransparentOperators(plan)));
        }
    }

    if (outputs.empty() && rte->eref && rte->eref->colnames) {
        LogicalOperator* producer = SkipTransparentOperators(plan);
        if (producer && producer->type == LogicalOperatorType::LOGICAL_GET) {
            auto* get = static_cast<LogicalGet*>(producer);
            size_t column_count = list_length(rte->eref->colnames);
            for (size_t idx = 0; idx < column_count; ++idx) {
                Node* column_name = (Node*)list_nth(rte->eref->colnames, idx);
                std::string name = column_name ? strVal(column_name) : "col" + std::to_string(idx + 1);
                pg_bindings_.push_back({
                    PGBindingKey{0, rtindex, static_cast<int>(idx + 1)},
                    ColumnBinding{get->table_index, ProjectionIndex{idx}}
                });
            }
            return;
        }
    }

    if (!outputs.empty()) {
        for (size_t idx = 0; idx < outputs.size(); ++idx) {
            pg_bindings_.push_back({
                PGBindingKey{0, rtindex, static_cast<int>(idx + 1)},
                outputs[idx].binding
            });
        }
    }
}

void YaapAdapter::PropagateUnaryCardinality(LogicalOperator& op) {
    if (op.children.size() == 1) {
        op.estimated_cardinality = op.children[0]->estimated_cardinality;
    }
}

void YaapAdapter::PropagateCrossProductCardinality(LogicalCrossProduct& op) {
    if (op.children.size() != 2) {
        return;
    }
    size_t left = op.children[0]->estimated_cardinality;
    size_t right = op.children[1]->estimated_cardinality;
    if (left == 0 || right == 0) {
        op.estimated_cardinality = 0;
        return;
    }
    op.estimated_cardinality = left * right;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateFromExprList(::List* fromlist) {
    if (fromlist == nullptr || list_length(fromlist) == 0) return nullptr;
    
    // Bottom-up: if multiple tables, we build a left-deep cross product tree
    ListCell* lc;
    std::unique_ptr<LogicalOperator> left_child = nullptr;

    foreach(lc, fromlist) {
        ::Node* node = (::Node*)lfirst(lc);
        auto child = TranslateFromNode(node);
        if (!child) return nullptr;

        if (!left_child) {
            left_child = std::move(child);
        } else {
            auto cross_product = std::make_unique<LogicalCrossProduct>();
            cross_product->children.push_back(std::move(left_child));
            cross_product->children.push_back(std::move(child));
            PropagateCrossProductCardinality(*cross_product);
            left_child = std::move(cross_product);
        }
    }
    return left_child;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateFromNode(::Node* pg_node) {
    if (!pg_node) return nullptr;

    if (IsA(pg_node, RangeTblRef)) {
        RangeTblRef* rtref = (RangeTblRef*)pg_node;
        RangeTblEntry* rte = GetRte(rtref->rtindex);
        if (rte->rtekind == RTE_RELATION) {
            TableIndex table_index = GenerateTableIndex();
            auto get = std::make_unique<LogicalGet>(
                table_index,
                rtref->rtindex,
                static_cast<unsigned int>(rte->relid),
                GetRteName(rtref->rtindex));
            if (rte->eref && rte->eref->colnames) {
                const size_t column_count = list_length(rte->eref->colnames);
                get->output_names.reserve(column_count);
				get->output_types.reserve(column_count);
				Relation rel = OidIsValid(rte->relid) ? relation_open(rte->relid, NoLock) : nullptr;
				TupleDesc tupdesc = rel != nullptr ? RelationGetDescr(rel) : nullptr;
                for (size_t idx = 0; idx < column_count; ++idx) {
                    Node *column_name = (Node *) list_nth(rte->eref->colnames, idx);
                    get->output_names.push_back(column_name ? strVal(column_name) : "col" + std::to_string(idx + 1));
					ColumnTypeInfo type_info{};
					if (tupdesc != nullptr && idx < static_cast<size_t>(tupdesc->natts))
					{
						Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(idx));
						if (!attr->attisdropped)
						{
							type_info.type_oid = static_cast<uint32_t>(attr->atttypid);
							type_info.typmod = attr->atttypmod;
						}
					}
					get->output_types.push_back(type_info);
                }
				if (rel != nullptr)
					relation_close(rel, NoLock);
            }
            get->estimated_cardinality = EstimateBaseCardinality(rte);
            RegisterOutputBindings(rtref->rtindex, rte, get.get());
            return get;
        }

        if (rte->rtekind == RTE_SUBQUERY) {
            if (!rte->subquery || !IsA(rte->subquery, Query)) {
                throw std::runtime_error("Unsupported subquery RTE");
            }
            YaapAdapter child(this);
            child.next_table_index_ = next_table_index_;
            child.cte_scopes_ = cte_scopes_;
            auto subquery = child.TranslatePGQuery((::Query*)rte->subquery);
            if (!subquery) {
                throw std::runtime_error("Failed to translate subquery RTE");
            }
            next_table_index_ = child.next_table_index_;
            RegisterOutputBindings(rtref->rtindex, rte, subquery.get());
            return subquery;
        }

        if (rte->rtekind == RTE_CTE) {
            if (rte->self_reference) {
                throw std::runtime_error("Unsupported recursive CTE");
            }
            CommonTableExpr* cte = nullptr;
            size_t found_scope_idx = cte_scopes_.size();
            if (!cte_scopes_.empty() && rte->ctelevelsup < cte_scopes_.size()) {
                size_t target_idx = cte_scopes_.size() - 1 - rte->ctelevelsup;
                for (auto* entry : cte_scopes_[target_idx]) {
                    if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0) {
                        cte = entry;
                        found_scope_idx = target_idx;
                        break;
                    }
                }
            }
            if (!cte) {
                for (size_t s = cte_scopes_.size(); s-- > 0;) {
                    for (auto* entry : cte_scopes_[s]) {
                        if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0) {
                            cte = entry;
                            found_scope_idx = s;
                            break;
                        }
                    }
                    if (cte) break;
                }
            }
            if (!cte || !cte->ctequery || !IsA(cte->ctequery, Query)) {
                throw std::runtime_error("Unsupported CTE RTE");
            }
            YaapAdapter child(this);
            child.next_table_index_ = next_table_index_;
            if (found_scope_idx < cte_scopes_.size()) {
                child.cte_scopes_.assign(cte_scopes_.begin(), cte_scopes_.begin() + found_scope_idx + 1);
            } else {
                child.cte_scopes_ = cte_scopes_;
            }
            auto cte_plan = child.TranslatePGQuery((::Query*)cte->ctequery);
            if (!cte_plan) {
                throw std::runtime_error("Failed to translate CTE RTE");
            }
            next_table_index_ = child.next_table_index_;
            RegisterOutputBindings(rtref->rtindex, rte, cte_plan.get());
            return cte_plan;
        }

        throw std::runtime_error("Unsupported range table entry kind");
    }
    
    if (IsA(pg_node, JoinExpr)) {
        JoinExpr* jexpr = (JoinExpr*)pg_node;
        
        auto left_child = TranslateFromNode(jexpr->larg);
        auto right_child = TranslateFromNode(jexpr->rarg);

        if (!left_child || !right_child) {
            throw std::runtime_error("Failed to translate children of JoinExpr");
        }

        auto join_op = std::make_unique<LogicalComparisonJoin>(MapPGJoinType(jexpr->jointype));
        join_op->children.push_back(std::move(left_child));
        join_op->children.push_back(std::move(right_child));
        if (join_op->children[0]->estimated_cardinality != 0 &&
            join_op->children[1]->estimated_cardinality != 0) {
            join_op->estimated_cardinality =
                join_op->children[0]->estimated_cardinality * join_op->children[1]->estimated_cardinality;
        }

        // Translate the ON condition
        if (jexpr->quals != nullptr) {
            auto join_cond = TranslateExpression(jexpr->quals);
            if (!join_cond) {
                throw std::runtime_error("Failed to translate JoinExpr quals");
            }
            join_op->conditions.push_back(std::move(join_cond));
        }

        return std::move(join_op);
    }

    throw std::runtime_error(std::string("Unsupported FROM node type: ") + std::to_string(nodeTag(pg_node)));
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateSetOperation(::Query* pg_query, ::Node* setop_node) {
    if (!setop_node) {
        throw std::runtime_error("Set operation query missing setOperations tree");
    }

    if (IsA(setop_node, RangeTblRef)) {
        return TranslateFromNode(setop_node);
    }

    if (!IsA(setop_node, SetOperationStmt)) {
        throw std::runtime_error("Unsupported set operation node type");
    }

    auto* setop_stmt = (SetOperationStmt*)setop_node;
    if (setop_stmt->op != SETOP_UNION &&
        setop_stmt->op != SETOP_INTERSECT &&
        setop_stmt->op != SETOP_EXCEPT) {
        throw std::runtime_error("Unsupported query shape: set operation type");
    }
    if ((setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT) && setop_stmt->all) {
        throw std::runtime_error("Unsupported query shape: INTERSECT ALL / EXCEPT ALL");
    }

    auto left = TranslateSetOperation(pg_query, setop_stmt->larg);
    auto right = TranslateSetOperation(pg_query, setop_stmt->rarg);
    if (!left || !right) {
        throw std::runtime_error("Failed to translate set operation children");
    }

    auto left_outputs = CollectProducedOutputs(left.get());
    auto right_outputs = CollectProducedOutputs(right.get());
    if (left_outputs.empty() || right_outputs.empty() || left_outputs.size() != right_outputs.size()) {
        throw std::runtime_error("Set operation children must expose the same output width");
    }

    if (setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT) {
        auto join_op = std::make_unique<LogicalComparisonJoin>(
            setop_stmt->op == SETOP_INTERSECT ? JOIN_SEMI : JOIN_ANTI);
        join_op->null_keys_match = true;
        for (size_t idx = 0; idx < left_outputs.size(); ++idx) {
            auto eq = std::make_unique<BoundFunctionExpression>("=", InvalidOid);
            eq->children.push_back(std::make_unique<BoundColumnRefExpression>(
                left_outputs[idx].binding, "setop_l", left_outputs[idx].name));
            eq->children.push_back(std::make_unique<BoundColumnRefExpression>(
                right_outputs[idx].binding, "setop_r", right_outputs[idx].name));
            join_op->conditions.push_back(std::move(eq));
        }
        join_op->children.push_back(std::move(left));
        join_op->children.push_back(std::move(right));
        join_op->estimated_cardinality = join_op->children[0] ? join_op->children[0]->estimated_cardinality : 0;

        auto distinct = std::make_unique<LogicalDistinct>();
        for (size_t idx = 0; idx < left_outputs.size(); ++idx) {
            distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                left_outputs[idx].binding, "setop_l", left_outputs[idx].name));
        }
        distinct->children.push_back(std::move(join_op));
        PropagateUnaryCardinality(*distinct);
        return distinct;
    }

    auto setop = std::make_unique<LogicalSetOperation>(GenerateTableIndex(), SetOperationType::UNION, true);
    setop->output_names.reserve(left_outputs.size());
    for (const auto& output : left_outputs) {
        setop->output_names.push_back(output.name);
    }
    setop->children.push_back(std::move(left));
    setop->children.push_back(std::move(right));
    size_t left_cardinality = setop->children[0] ? setop->children[0]->estimated_cardinality : 0;
    size_t right_cardinality = setop->children[1] ? setop->children[1]->estimated_cardinality : 0;
    setop->estimated_cardinality = left_cardinality + right_cardinality;
    if (!setop_stmt->all) {
        auto distinct = std::make_unique<LogicalDistinct>();
        for (size_t idx = 0; idx < setop->output_names.size(); ++idx) {
            distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{setop->table_index, ProjectionIndex{idx}},
                "setop",
                setop->output_names[idx]));
        }
        distinct->children.push_back(std::move(setop));
        PropagateUnaryCardinality(*distinct);
        return distinct;
    }
    return setop;
}

std::unique_ptr<Expression> YaapAdapter::TranslateExpression(::Node* pg_expr) {
    if (!pg_expr) return nullptr;

    if (IsA(pg_expr, Var)) {
        Var* var = (Var*)pg_expr;
        RangeTblEntry* rte = GetRte(var);
        if (rte->rtekind == RTE_GROUP && rte->groupexprs != nullptr &&
            var->varattno > 0 && var->varattno <= list_length(rte->groupexprs)) {
            return TranslateExpression((::Node*)list_nth(rte->groupexprs, var->varattno - 1));
        }

        auto result = std::make_unique<BoundColumnRefExpression>(
            GetBaseColumnBinding(var),
            GetRteName(var),
            GetColumnName(var));
        if (rte != nullptr && rte->rtekind == RTE_RELATION && var->varattno > 0) {
            Relation relation = RelationIdGetRelation(rte->relid);
            if (relation != nullptr) {
                TupleDesc desc = RelationGetDescr(relation);
                if (var->varattno <= desc->natts)
                    result->not_null = TupleDescAttr(desc, var->varattno - 1)->attnotnull;
                RelationClose(relation);
            }
        }
        return result;
    }

    if (IsA(pg_expr, FuncExpr)) {
        FuncExpr* func = (FuncExpr*)pg_expr;
        std::string function_name = get_func_name(func->funcid);
        if (IsPrefixSliceFunc(function_name, func->args)) {
            auto prefix_expr = std::make_unique<BoundFunctionExpression>("prefix_slice", func->funcid);
            auto base_expr = TranslateExpression((::Node *) list_nth(func->args, 0));
            auto len_expr = TranslateExpression((::Node *) list_nth(func->args, 2));
            if (!base_expr || !len_expr) {
                throw std::runtime_error("Failed to translate substring prefix arguments");
            }
            prefix_expr->children.push_back(std::move(base_expr));
            prefix_expr->children.push_back(std::move(len_expr));
            return prefix_expr;
        }
        std::vector<std::unique_ptr<Expression>> translated_args;
        ListCell* lc;
        foreach(lc, func->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(arg);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate FuncExpr argument");
            }
            translated_args.push_back(std::move(child_expr));
        }

        if (translated_args.size() == 1 &&
            translated_args[0]->type == ExpressionType::BOUND_CONSTANT &&
            (function_name == "int8" || function_name == "int4" || function_name == "int2" ||
             function_name == "numeric" || function_name == "float8" || function_name == "float4")) {
            return std::move(translated_args[0]);
        }
        if (translated_args.size() == 2 &&
            function_name == "numeric" &&
            translated_args[0]->type == ExpressionType::BOUND_CONSTANT &&
            translated_args[1]->type == ExpressionType::BOUND_CONSTANT) {
            return std::move(translated_args[0]);
        }

        auto duck_expr = std::make_unique<BoundFunctionExpression>(function_name, func->funcid);
        duck_expr->children = std::move(translated_args);
        return duck_expr;
    }

    if (IsA(pg_expr, OpExpr)) {
        OpExpr* op = (OpExpr*)pg_expr;
        std::string op_name = get_opname(op->opno);
        auto duck_expr = std::make_unique<BoundFunctionExpression>(op_name, op->opno);
        
        ListCell* lc;
        foreach(lc, op->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(arg);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate OpExpr argument");
            }
            duck_expr->children.push_back(std::move(child_expr));
        }
        if (duck_expr->children.size() == 2 &&
            duck_expr->children[0]->type == ExpressionType::BOUND_CONSTANT &&
            duck_expr->children[1]->type == ExpressionType::BOUND_CONSTANT &&
            (op_name == "+" || op_name == "-" || op_name == "*")) {
            const auto* lhs = static_cast<const BoundConstantExpression*>(duck_expr->children[0].get());
            const auto* rhs = static_cast<const BoundConstantExpression*>(duck_expr->children[1].get());
            if (!lhs->is_null && !rhs->is_null) {
                auto parse_i64 = [](const std::string& s, int64_t& out) -> bool {
                    if (s.empty()) return false;
                    char* end = nullptr;
                    errno = 0;
                    long long v = std::strtoll(s.c_str(), &end, 10);
                    if (errno != 0 || end != s.c_str() + s.size()) return false;
                    out = static_cast<int64_t>(v);
                    return true;
                };
                int64_t lv = 0, rv = 0, res = 0;
                if (parse_i64(lhs->value, lv) && parse_i64(rhs->value, rv)) {
                    bool ok = false;
                    if (op_name == "+") ok = !__builtin_add_overflow(lv, rv, &res);
                    else if (op_name == "-") ok = !__builtin_sub_overflow(lv, rv, &res);
                    else if (op_name == "*") ok = !__builtin_mul_overflow(lv, rv, &res);
                    if (ok) {
                        return std::make_unique<BoundConstantExpression>(std::to_string(res), false);
                    }
                }
                if (op_name == "+" || op_name == "-") {
                    const bool is_add = (op_name == "+");
                    if (lhs->type_oid == DATEOID && rhs->type_oid == INTERVALOID) {
                        Oid out_oid = InvalidOid;
                        std::string out_val;
                        if (TryFoldDateIntervalConst(lhs->value.c_str(), rhs->value.c_str(), is_add, out_oid, out_val)) {
                            return std::make_unique<BoundConstantExpression>(std::move(out_val), false, out_oid, -1);
                        }
                    } else if (is_add && lhs->type_oid == INTERVALOID && rhs->type_oid == DATEOID) {
                        Oid out_oid = InvalidOid;
                        std::string out_val;
                        if (TryFoldDateIntervalConst(rhs->value.c_str(), lhs->value.c_str(), true, out_oid, out_val)) {
                            return std::make_unique<BoundConstantExpression>(std::move(out_val), false, out_oid, -1);
                        }
                    } else if (lhs->type_oid == DATEOID &&
                               (rhs->type_oid == INT2OID || rhs->type_oid == INT4OID || rhs->type_oid == INT8OID)) {
                        int64_t days = 0;
                        if (rhs->has_int64_value) {
                            days = rhs->int64_value;
                        } else if (!parse_i64(rhs->value, days)) {
                            days = std::numeric_limits<int64_t>::max();
                        }
                        std::string out_val;
                        if (days != std::numeric_limits<int64_t>::max() &&
                            TryFoldDateIntConst(lhs->value.c_str(), days, is_add, out_val)) {
                            return std::make_unique<BoundConstantExpression>(std::move(out_val), false, DATEOID, -1);
                        }
                    } else if (is_add && rhs->type_oid == DATEOID &&
                               (lhs->type_oid == INT2OID || lhs->type_oid == INT4OID || lhs->type_oid == INT8OID)) {
                        int64_t days = 0;
                        if (lhs->has_int64_value) {
                            days = lhs->int64_value;
                        } else if (!parse_i64(lhs->value, days)) {
                            days = std::numeric_limits<int64_t>::max();
                        }
                        std::string out_val;
                        if (days != std::numeric_limits<int64_t>::max() &&
                            TryFoldDateIntConst(rhs->value.c_str(), days, true, out_val)) {
                            return std::make_unique<BoundConstantExpression>(std::move(out_val), false, DATEOID, -1);
                        }
                    }
                }
            }
        }
        return duck_expr;
    }

    if (IsA(pg_expr, DistinctExpr)) {
        DistinctExpr* op = (DistinctExpr*)pg_expr;
        auto duck_expr = std::make_unique<BoundFunctionExpression>("distinct", op->opno);

        ListCell* lc;
        foreach(lc, op->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(arg);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate DistinctExpr argument");
            }
            duck_expr->children.push_back(std::move(child_expr));
        }
        return duck_expr;
    }

    if (IsA(pg_expr, NullIfExpr)) {
        NullIfExpr* op = (NullIfExpr*)pg_expr;
        auto duck_expr = std::make_unique<BoundFunctionExpression>("nullif", op->opno);

        ListCell* lc;
        foreach(lc, op->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(arg);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate NullIfExpr argument");
            }
            duck_expr->children.push_back(std::move(child_expr));
        }
        return duck_expr;
    }

    if (IsA(pg_expr, BoolExpr)) {
        BoolExpr* b = (BoolExpr*)pg_expr;
        auto bool_expr = std::make_unique<BoundConjunctionExpression>(b->boolop);
        
        ListCell* lc;
        foreach(lc, b->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(arg);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate BoolExpr argument");
            }
            bool_expr->children.push_back(std::move(child_expr));
        }
        return bool_expr;
    }

    if (IsA(pg_expr, ScalarArrayOpExpr)) {
        ScalarArrayOpExpr* saop = (ScalarArrayOpExpr*)pg_expr;
        std::vector<std::unique_ptr<Expression>> translated_args;
        ListCell* lc;
        int arg_idx = 0;
        foreach(lc, saop->args) {
            ::Node* arg = (::Node*)lfirst(lc);
            std::unique_ptr<Expression> child_expr;
            if (arg_idx == 1 && arg != nullptr && IsA(arg, Const)) {
                Const* con = (Const*)arg;
                Oid elem_type = !con->constisnull ? get_element_type(con->consttype) : InvalidOid;
                if (OidIsValid(elem_type)) {
                    int16 typlen;
                    bool typbyval;
                    char typalign;
                    get_typlenbyvalalign(elem_type, &typlen, &typbyval, &typalign);
                    Datum* elems = nullptr;
                    bool* nulls = nullptr;
                    int nelems = 0;
                    deconstruct_array(DatumGetArrayTypeP(con->constvalue),
                                      elem_type, typlen, typbyval, typalign,
                                      &elems, &nulls, &nelems);
                    Oid output_func;
                    bool is_varlena;
                    getTypeOutputInfo(elem_type, &output_func, &is_varlena);
                    auto array_expr = std::make_unique<BoundFunctionExpression>("array", InvalidOid);
                    for (int i = 0; i < nelems; ++i) {
                        if (nulls[i]) {
                            array_expr->children.push_back(std::make_unique<BoundConstantExpression>("NULL", true));
                        } else {
                            char* val = OidOutputFunctionCall(output_func, elems[i]);
                            array_expr->children.push_back(std::make_unique<BoundConstantExpression>(val, false));
                        }
                    }
                    child_expr = std::move(array_expr);
                }
            }
            if (!child_expr) {
                child_expr = TranslateExpression(arg);
            }
            if (!child_expr) {
                throw std::runtime_error("Failed to translate ScalarArrayOpExpr argument");
            }
            translated_args.push_back(std::move(child_expr));
            ++arg_idx;
        }
        if (translated_args.size() == 2) {
            auto rewritten = TryRewriteScalarArrayMembership(saop->useOr,
                                                             saop->opno,
                                                             *translated_args[0],
                                                             *translated_args[1]);
            if (rewritten) {
                return rewritten;
            }
        }
        auto sa_expr = std::make_unique<BoundFunctionExpression>(
            saop->useOr ? "any" : "all",
            saop->opno);
        for (auto &arg : translated_args) {
            sa_expr->children.push_back(std::move(arg));
        }
        return sa_expr;
    }

    if (IsA(pg_expr, NullTest)) {
        NullTest* test = (NullTest*)pg_expr;
        auto null_expr = std::make_unique<BoundFunctionExpression>(
            test->nulltesttype == IS_NULL ? "is_null" : "is_not_null",
            InvalidOid);
        auto child_expr = TranslateExpression((::Node*)test->arg);
        if (!child_expr) {
            throw std::runtime_error("Failed to translate NullTest argument");
        }
        null_expr->children.push_back(std::move(child_expr));
        return null_expr;
    }

    if (IsA(pg_expr, BooleanTest)) {
        BooleanTest* test = (BooleanTest*)pg_expr;
        static const char* names[] = {
            "is_true", "is_not_true", "is_false", "is_not_false", "is_unknown", "is_not_unknown"
        };
        auto bool_test = std::make_unique<BoundFunctionExpression>(
            names[test->booltesttype],
            InvalidOid);
        auto child_expr = TranslateExpression((::Node*)test->arg);
        if (!child_expr) {
            throw std::runtime_error("Failed to translate BooleanTest argument");
        }
        bool_test->children.push_back(std::move(child_expr));
        return bool_test;
    }

    if (IsA(pg_expr, ArrayExpr)) {
        ArrayExpr* array = (ArrayExpr*)pg_expr;
        auto array_expr = std::make_unique<BoundFunctionExpression>("array", InvalidOid);
        ListCell* lc;
        foreach(lc, array->elements) {
            ::Node* element = (::Node*)lfirst(lc);
            auto child_expr = TranslateExpression(element);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate ArrayExpr element");
            }
            array_expr->children.push_back(std::move(child_expr));
        }
        return array_expr;
    }

    if (IsA(pg_expr, ArrayCoerceExpr)) {
        ArrayCoerceExpr* ac = (ArrayCoerceExpr*)pg_expr;
        if (ac->arg != nullptr && IsA(ac->arg, ArrayExpr)) {
            ArrayExpr* array = (ArrayExpr*)ac->arg;
            auto array_expr = std::make_unique<BoundFunctionExpression>("array", InvalidOid);
            ListCell* lc;
            foreach(lc, array->elements) {
                ::Node* element = (::Node*)lfirst(lc);
                auto child_expr = TranslateExpression(element);
                if (!child_expr) {
                    throw std::runtime_error("Failed to translate ArrayCoerceExpr element");
                }
                array_expr->children.push_back(std::move(child_expr));
            }
            return array_expr;
        }
        if (ac->arg != nullptr && IsA(ac->arg, Const)) {
            Const* con = (Const*)ac->arg;
            Oid elem_type = !con->constisnull ? get_element_type(con->consttype) : InvalidOid;
            if (OidIsValid(elem_type)) {
                int16 typlen;
                bool typbyval;
                char typalign;
                get_typlenbyvalalign(elem_type, &typlen, &typbyval, &typalign);
                Datum* elems = nullptr;
                bool* nulls = nullptr;
                int nelems = 0;
                deconstruct_array(DatumGetArrayTypeP(con->constvalue),
                                  elem_type, typlen, typbyval, typalign,
                                  &elems, &nulls, &nelems);
                Oid output_func;
                bool is_varlena;
                getTypeOutputInfo(elem_type, &output_func, &is_varlena);
                auto array_expr = std::make_unique<BoundFunctionExpression>("array", InvalidOid);
                for (int i = 0; i < nelems; ++i) {
                    if (nulls[i]) {
                        array_expr->children.push_back(std::make_unique<BoundConstantExpression>("NULL", true));
                    } else {
                        char* val = OidOutputFunctionCall(output_func, elems[i]);
                        array_expr->children.push_back(std::make_unique<BoundConstantExpression>(val, false));
                    }
                }
                return array_expr;
            }
        }
        return TranslateExpression((::Node*)ac->arg);
    }

    if (IsA(pg_expr, RowCompareExpr)) {
        RowCompareExpr* row = (RowCompareExpr*)pg_expr;
        auto row_expr = std::make_unique<BoundFunctionExpression>("row_compare", InvalidOid);
        ListCell* lc;
        foreach(lc, row->largs) {
            auto child_expr = TranslateExpression((::Node*)lfirst(lc));
            if (!child_expr) {
                throw std::runtime_error("Failed to translate RowCompareExpr lhs");
            }
            row_expr->children.push_back(std::move(child_expr));
        }
        foreach(lc, row->rargs) {
            auto child_expr = TranslateExpression((::Node*)lfirst(lc));
            if (!child_expr) {
                throw std::runtime_error("Failed to translate RowCompareExpr rhs");
            }
            row_expr->children.push_back(std::move(child_expr));
        }
        return row_expr;
    }

    if (IsA(pg_expr, RelabelType)) {
        RelabelType* relabel = (RelabelType*)pg_expr;
        return TranslateExpression((::Node*)relabel->arg);
    }

    if (IsA(pg_expr, CoerceViaIO)) {
        CoerceViaIO* coercion = (CoerceViaIO*)pg_expr;
        auto inner = TranslateExpression((::Node*)coercion->arg);
        if (!inner) {
            return nullptr;
        }
        const Oid dst_oid = coercion->resulttype;
        const Oid src_oid = coercion->arg ? exprType((::Node*)coercion->arg) : InvalidOid;
        const bool dst_is_string = (dst_oid == TEXTOID || dst_oid == VARCHAROID || dst_oid == BPCHAROID);
        const bool src_is_string = (src_oid == TEXTOID || src_oid == VARCHAROID || src_oid == BPCHAROID || src_oid == UNKNOWNOID);
        if (dst_is_string && !src_is_string && OidIsValid(src_oid)) {
            auto cast_fn = std::make_unique<BoundFunctionExpression>("cast_to_text", InvalidOid);
            cast_fn->children.push_back(std::move(inner));
            return cast_fn;
        }
        return inner;
    }

    if (IsA(pg_expr, CollateExpr)) {
        CollateExpr* collate = (CollateExpr*)pg_expr;
        return TranslateExpression((::Node*)collate->arg);
    }

    if (IsA(pg_expr, CoalesceExpr)) {
        CoalesceExpr* coalesce_expr = (CoalesceExpr*)pg_expr;
        auto duck_expr = std::make_unique<BoundFunctionExpression>("coalesce", InvalidOid);
        ListCell* lc;
        foreach(lc, coalesce_expr->args) {
            auto arg_expr = TranslateExpression((::Node*)lfirst(lc));
            if (!arg_expr) {
                throw std::runtime_error("Failed to translate CoalesceExpr argument");
            }
            duck_expr->children.push_back(std::move(arg_expr));
        }
        return duck_expr;
    }

    if (IsA(pg_expr, CaseTestExpr)) {
        if (!case_test_arg_stack_.empty() && case_test_arg_stack_.back() != nullptr) {
            return TranslateExpression(case_test_arg_stack_.back());
        }
        throw std::runtime_error("Unsupported CaseTestExpr outside CaseExpr context");
    }

    if (IsA(pg_expr, CaseExpr)) {
        CaseExpr* case_expr = (CaseExpr*)pg_expr;
        auto duck_expr = std::make_unique<BoundFunctionExpression>("case", InvalidOid);

        struct CaseArgGuard {
            std::vector<::Node*>& stack;
            bool pushed = false;
            CaseArgGuard(std::vector<::Node*>& s, ::Node* arg) : stack(s) {
                if (arg != nullptr) {
                    stack.push_back(arg);
                    pushed = true;
                }
            }
            ~CaseArgGuard() {
                if (pushed) stack.pop_back();
            }
        } guard(case_test_arg_stack_, (::Node*)case_expr->arg);

        ListCell* lc;
        foreach(lc, case_expr->args) {
            CaseWhen* when = (CaseWhen*)lfirst(lc);
            auto when_expr = std::make_unique<BoundFunctionExpression>("when", InvalidOid);

            auto cond_expr = TranslateExpression((::Node*)when->expr);
            if (!cond_expr) {
                throw std::runtime_error("Failed to translate CaseExpr condition");
            }
            when_expr->children.push_back(std::move(cond_expr));

            auto result_expr = TranslateExpression((::Node*)when->result);
            if (!result_expr) {
                throw std::runtime_error("Failed to translate CaseExpr result");
            }
            when_expr->children.push_back(std::move(result_expr));
            duck_expr->children.push_back(std::move(when_expr));
        }

        if (case_expr->defresult != nullptr) {
            auto else_expr = TranslateExpression((::Node*)case_expr->defresult);
            if (!else_expr) {
                throw std::runtime_error("Failed to translate CaseExpr default");
            }
            duck_expr->children.push_back(std::move(else_expr));
        }
        return duck_expr;
    }

    if (IsA(pg_expr, Aggref)) {
        Aggref* agg = (Aggref*)pg_expr;
        auto aggregate = std::make_unique<BoundAggregateExpression>(
            get_func_name(agg->aggfnoid),
            agg->aggfnoid,
            agg->aggdistinct != nullptr);

        ListCell* lc;
        foreach(lc, agg->args) {
            TargetEntry* arg_te = (TargetEntry*)lfirst(lc);
            if (arg_te->resjunk) {
                continue;
            }
            auto child_expr = TranslateExpression((::Node*)arg_te->expr);
            if (!child_expr) {
                throw std::runtime_error("Failed to translate Aggref argument");
            }
            aggregate->children.push_back(std::move(child_expr));
        }

        return aggregate;
    }

    if (IsA(pg_expr, WindowFunc)) {
        WindowFunc* window = (WindowFunc*)pg_expr;
        std::string function_name = get_func_name(window->winfnoid);
        if (!IsSupportedWindowFunctionName(function_name)) {
            throw std::runtime_error("Unsupported window function: " + function_name);
        }
        auto fn = std::make_unique<BoundFunctionExpression>(function_name, window->winfnoid);
        fn->winref = window->winref;
        ListCell* lc;
        foreach(lc, window->args) {
            auto arg_expr = TranslateExpression((::Node*)lfirst(lc));
            if (!arg_expr) {
                throw std::runtime_error("Failed to translate WindowFunc argument");
            }
            fn->children.push_back(std::move(arg_expr));
        }
        return fn;
    }

    if (IsA(pg_expr, SubLink)) {
        SubLink* sublink = (SubLink*)pg_expr;
        auto subquery_expr = std::make_unique<BoundSubqueryExpression>(
            static_cast<int>(sublink->subLinkType),
            SubLinkName(static_cast<int>(sublink->subLinkType)));

        if (sublink->subselect != nullptr && IsA(sublink->subselect, Query)) {
            YaapAdapter child(this);
            child.next_table_index_ = next_table_index_;
            child.cte_scopes_ = cte_scopes_;
            auto plan = child.TranslatePGQuery((::Query*)sublink->subselect);
            if (!plan) {
                throw std::runtime_error("Failed to translate SubLink subquery");
            }
            next_table_index_ = child.next_table_index_;
            subquery_expr->subquery_plan = std::move(plan);
        }

        if (sublink->testexpr != nullptr) {
            auto testexpr = TranslateExpression(sublink->testexpr);
            if (!testexpr) {
                throw std::runtime_error("Failed to translate SubLink test expression");
            }
            subquery_expr->children.push_back(std::move(testexpr));
        }
        return subquery_expr;
    }

    if (IsA(pg_expr, GroupingFunc)) {
        auto* gf = (GroupingFunc*)pg_expr;
        auto fn = std::make_unique<BoundFunctionExpression>("__grouping_func", INT4OID);
        ListCell* lc;
        foreach(lc, gf->refs) {
            fn->children.push_back(std::make_unique<BoundConstantExpression>(
                std::to_string(lfirst_int(lc)), false, INT4OID, -1));
        }
        return fn;
    }

    if (IsA(pg_expr, Const)) {
        Const* con = (Const*)pg_expr;
        if (con->constisnull) {
            return std::make_unique<BoundConstantExpression>("NULL", true, con->consttype, con->consttypmod);
        }

        Oid output_func;
        bool is_varlena;
        getTypeOutputInfo(con->consttype, &output_func, &is_varlena);
        char* value = OidOutputFunctionCall(output_func, con->constvalue);
        auto out = std::make_unique<BoundConstantExpression>(value, false, con->consttype, con->consttypmod);
        switch (con->consttype) {
            case INT2OID:
                out->has_int64_value = true;
                out->int64_value = DatumGetInt16(con->constvalue);
                break;
            case INT4OID:
                out->has_int64_value = true;
                out->int64_value = DatumGetInt32(con->constvalue);
                break;
            case INT8OID:
                out->has_int64_value = true;
                out->int64_value = DatumGetInt64(con->constvalue);
                break;
            case FLOAT4OID:
                out->has_float8_value = true;
                out->float8_value = DatumGetFloat4(con->constvalue);
                break;
            case FLOAT8OID:
                out->has_float8_value = true;
                out->float8_value = DatumGetFloat8(con->constvalue);
                break;
            default:
                break;
        }
        return out;
    }

    if (IsA(pg_expr, Param)) {
        Param* param = (Param*)pg_expr;
        return std::make_unique<BoundConstantExpression>(
            "param$" + std::to_string(param->paramid), false);
    }

    if (IsA(pg_expr, Integer)) {
        const int64_t v = intVal(pg_expr);
        auto out = std::make_unique<BoundConstantExpression>(std::to_string(v), false, INT4OID, -1);
        out->has_int64_value = true;
        out->int64_value = v;
        return out;
    }

    if (IsA(pg_expr, Float)) {
        return std::make_unique<BoundConstantExpression>(std::to_string(floatVal(pg_expr)), false);
    }

    if (IsA(pg_expr, String)) {
        return std::make_unique<BoundConstantExpression>(strVal(pg_expr), false);
    }

    if (IsA(pg_expr, Boolean)) {
        return std::make_unique<BoundConstantExpression>(boolVal(pg_expr) ? "true" : "false", false);
    }

    if (IsA(pg_expr, TypeCast)) {
        TypeCast* cast = (TypeCast*)pg_expr;
        return TranslateExpression(cast->arg);
    }

    if (IsA(pg_expr, A_Const)) {
        A_Const* con = (A_Const*)pg_expr;
        if (con->isnull) {
            return std::make_unique<BoundConstantExpression>("NULL", true);
        }

        if (IsA(&con->val.node, Integer)) {
            return std::make_unique<BoundConstantExpression>(std::to_string(intVal(&con->val.node)), false);
        }
        if (IsA(&con->val.node, Float)) {
            return std::make_unique<BoundConstantExpression>(strVal(&con->val.node), false);
        }
        if (IsA(&con->val.node, String)) {
            return std::make_unique<BoundConstantExpression>(strVal(&con->val.node), false);
        }
        if (IsA(&con->val.node, Boolean)) {
            return std::make_unique<BoundConstantExpression>(boolVal(&con->val.node) ? "true" : "false", false);
        }
    }

    throw std::runtime_error(std::string("Unsupported expression node type: ") + std::to_string(nodeTag(pg_expr)));
}

static std::vector<std::set<Index>> ExpandGroupingSetNode(GroupingSet* gs) {
    if (gs == nullptr) {
        return {{}};
    }
    switch (gs->kind) {
        case GROUPING_SET_EMPTY:
            return {{}};
        case GROUPING_SET_SIMPLE: {
            std::set<Index> refs;
            ListCell* lc;
            foreach(lc, gs->content) {
                refs.insert(static_cast<Index>(lfirst_int(lc)));
            }
            return {std::move(refs)};
        }
        case GROUPING_SET_ROLLUP: {
            std::vector<std::vector<std::set<Index>>> parts;
            ListCell* lc;
            foreach(lc, gs->content) {
                parts.push_back(ExpandGroupingSetNode((GroupingSet*)lfirst(lc)));
            }
            std::vector<std::set<Index>> out;
            for (size_t prefix_len = parts.size(); ; --prefix_len) {
                std::vector<std::set<Index>> cur = {{}};
                for (size_t i = 0; i < prefix_len; ++i) {
                    std::vector<std::set<Index>> next;
                    for (const auto& lhs : cur) {
                        for (const auto& rhs : parts[i]) {
                            std::set<Index> merged = lhs;
                            merged.insert(rhs.begin(), rhs.end());
                            next.push_back(std::move(merged));
                        }
                    }
                    cur = std::move(next);
                }
                for (auto& s : cur) {
                    out.push_back(std::move(s));
                }
                if (prefix_len == 0) {
                    break;
                }
            }
            return out;
        }
        case GROUPING_SET_CUBE: {
            std::vector<std::vector<std::set<Index>>> parts;
            ListCell* lc;
            foreach(lc, gs->content) {
                parts.push_back(ExpandGroupingSetNode((GroupingSet*)lfirst(lc)));
            }
            if (parts.size() > 16) {
                throw std::runtime_error("CUBE with more than 16 elements is not supported");
            }
            std::vector<std::set<Index>> out;
            const size_t total = size_t{1} << parts.size();
            for (size_t mask = total; mask-- > 0;) {
                std::vector<std::set<Index>> cur = {{}};
                for (size_t i = 0; i < parts.size(); ++i) {
                    if (((mask >> i) & 1u) == 0) {
                        continue;
                    }
                    std::vector<std::set<Index>> next;
                    for (const auto& lhs : cur) {
                        for (const auto& rhs : parts[i]) {
                            std::set<Index> merged = lhs;
                            merged.insert(rhs.begin(), rhs.end());
                            next.push_back(std::move(merged));
                        }
                    }
                    cur = std::move(next);
                }
                for (auto& s : cur) {
                    out.push_back(std::move(s));
                }
            }
            return out;
        }
        case GROUPING_SET_SETS: {
            std::vector<std::set<Index>> out;
            ListCell* lc;
            foreach(lc, gs->content) {
                auto sub = ExpandGroupingSetNode((GroupingSet*)lfirst(lc));
                for (auto& s : sub) {
                    out.push_back(std::move(s));
                }
            }
            return out;
        }
        default:
            throw std::runtime_error("Unsupported GroupingSet kind");
    }
}

static std::vector<std::set<Index>> ExpandQueryGroupingSets(::Query* pg_query) {
    if (pg_query == nullptr || pg_query->groupingSets == nullptr) {
        return {};
    }
    std::vector<std::set<Index>> cur = {{}};
    ListCell* lc;
    foreach(lc, pg_query->groupingSets) {
        auto part = ExpandGroupingSetNode((GroupingSet*)lfirst(lc));
        std::vector<std::set<Index>> next;
        for (const auto& lhs : cur) {
            for (const auto& rhs : part) {
                std::set<Index> merged = lhs;
                merged.insert(rhs.begin(), rhs.end());
                next.push_back(std::move(merged));
            }
        }
        cur = std::move(next);
    }
    return cur;
}

static void CollectExprColRefs(const Expression* expr,
                               std::vector<const BoundColumnRefExpression*>& out,
                               std::set<std::pair<size_t, size_t>>& seen) {
    if (!expr) {
        return;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            auto key = std::make_pair(col->binding.table_index.index, col->binding.column_index.index);
            if (seen.insert(key).second) {
                out.push_back(col);
            }
            break;
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            for (const auto& ch : fn->children) {
                CollectExprColRefs(ch.get(), out, seen);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            for (const auto& ch : agg->children) {
                CollectExprColRefs(ch.get(), out, seen);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            for (const auto& ch : conj->children) {
                CollectExprColRefs(ch.get(), out, seen);
            }
            break;
        }
        default:
            break;
    }
}

static std::unique_ptr<Expression> CloneExprWithBindingMap(
    const Expression* expr,
    const std::map<std::pair<size_t, size_t>, ColumnBinding>& bmap) {
    if (!expr) {
        return nullptr;
    }
    switch (expr->type) {
        case ExpressionType::BOUND_COLUMN_REF: {
            auto* col = static_cast<const BoundColumnRefExpression*>(expr);
            auto it = bmap.find({col->binding.table_index.index, col->binding.column_index.index});
            ColumnBinding new_b = (it != bmap.end()) ? it->second : col->binding;
            auto copy = std::make_unique<BoundColumnRefExpression>(new_b, col->table_name, col->column_name);
            copy->not_null = col->not_null;
            return copy;
        }
        case ExpressionType::BOUND_CONSTANT: {
            auto* con = static_cast<const BoundConstantExpression*>(expr);
            return std::make_unique<BoundConstantExpression>(con->value, con->is_null, con->type_oid, con->typmod);
        }
        case ExpressionType::BOUND_FUNCTION: {
            auto* fn = static_cast<const BoundFunctionExpression*>(expr);
            auto copy = std::make_unique<BoundFunctionExpression>(fn->function_name, fn->op_oid);
            copy->winref = fn->winref;
            for (const auto& ch : fn->children) {
                copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
            }
            return copy;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* agg = static_cast<const BoundAggregateExpression*>(expr);
            auto copy = std::make_unique<BoundAggregateExpression>(agg->function_name, agg->agg_oid, agg->is_distinct);
            for (const auto& ch : agg->children) {
                copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
            }
            return copy;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
            auto copy = std::make_unique<BoundConjunctionExpression>(conj->bool_expr_type);
            for (const auto& ch : conj->children) {
                copy->children.push_back(CloneExprWithBindingMap(ch.get(), bmap));
            }
            return copy;
        }
        default:
            throw std::runtime_error("Unsupported expression inside GROUPING SETS / ROLLUP");
    }
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateAggregate(::Query* pg_query,
                                                                   std::unique_ptr<LogicalOperator> input) {
    if (!pg_query->hasAggs && pg_query->groupClause == nullptr && pg_query->groupingSets == nullptr) {
        return input;
    }

    auto gsets = ExpandQueryGroupingSets(pg_query);
    auto raw_gfuncs = CollectQueryGroupingFuncs(pg_query);
    bool use_grouping_sets_expansion = false;
    if (pg_query->groupingSets != nullptr && !gsets.empty()) {
        if (gsets.size() > 1 || !raw_gfuncs.empty()) {
            use_grouping_sets_expansion = true;
        } else {
            /* Single grouping set: check if it drops any groupClause column. */
            ListCell* lc;
            foreach(lc, pg_query->groupClause) {
                auto* sgc = (SortGroupClause*)lfirst(lc);
                if (gsets[0].find(sgc->tleSortGroupRef) == gsets[0].end()) {
                    use_grouping_sets_expansion = true;
                    break;
                }
            }
        }
    }

    if (use_grouping_sets_expansion) {
        std::vector<Index> group_refs;
        std::vector<std::unique_ptr<Expression>> group_exprs;
        std::vector<std::string> raw_group_keys;
        std::vector<std::string> group_names;
        std::vector<Oid> group_type_oids;
        std::vector<int32> group_typmods;

        ListCell* lc;
        foreach(lc, pg_query->groupClause) {
            SortGroupClause* sgc = (SortGroupClause*)lfirst(lc);
            TargetEntry* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (!tle) {
                throw std::runtime_error("Group reference not found in targetList");
            }
            auto group_expr = TranslateExpression((::Node*)tle->expr);
            const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
            PromoteScalarSubqueryExpression(group_expr, input, *this);
            group_refs.push_back(sgc->tleSortGroupRef);
            group_names.push_back(
                tle->resname ? tle->resname : DerivedColumnName(group_expr.get(), group_names.size()));
            raw_group_keys.push_back(raw_group_key);
            group_type_oids.push_back(exprType((::Node*)tle->expr));
            group_typmods.push_back(exprTypmod((::Node*)tle->expr));
            group_exprs.push_back(std::move(group_expr));
        }

        auto aggrefs = CollectQueryAggregates(pg_query);
        std::set<std::string> aggregate_fingerprints;
        std::vector<std::unique_ptr<Expression>> agg_exprs;
        std::vector<std::string> raw_agg_keys;
        std::vector<std::string> agg_names;
        for (auto* aggref : aggrefs) {
            auto aggregate_expr = TranslateExpression(reinterpret_cast<::Node*>(aggref));
            const std::string raw_fingerprint = ExpressionSemanticKey(aggregate_expr.get());
            if (!aggregate_fingerprints.insert(raw_fingerprint).second) {
                continue;
            }
            PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
            agg_names.push_back(DerivedColumnName(aggregate_expr.get(), agg_names.size()));
            raw_agg_keys.push_back(raw_fingerprint);
            agg_exprs.push_back(std::move(aggregate_expr));
        }

        struct UniqueGroupingFunc {
            std::vector<Index> refs;
            std::string raw_key;
            std::string name;
        };
        std::vector<UniqueGroupingFunc> unique_gfuncs;
        std::set<std::string> gfunc_seen;
        for (auto* gf : raw_gfuncs) {
            auto gf_expr = TranslateExpression(reinterpret_cast<::Node*>(gf));
            const std::string raw_key = ExpressionSemanticKey(gf_expr.get());
            if (!gfunc_seen.insert(raw_key).second) {
                continue;
            }
            UniqueGroupingFunc entry;
            entry.raw_key = raw_key;
            entry.name = "grouping_" + std::to_string(unique_gfuncs.size() + 1);
            ListCell* rlc;
            foreach(rlc, gf->refs) {
                entry.refs.push_back(static_cast<Index>(lfirst_int(rlc)));
            }
            unique_gfuncs.push_back(std::move(entry));
        }

        /*
         * Hierarchical ROLLUP optimization:
         * When grouping sets form a nested superset chain S_0 >= S_1 >= ... >= S_m
         * (true for every ROLLUP(...)) and every aggregate is a non-distinct
         * decomposable aggregate (sum, min, max, avg), avoid materializing the raw
         * input rows and re-aggregating them m+1 times. Instead:
         *   input -> agg_0(S_0) -> cte_0 -> agg_1(S_1) -> cte_1 -> ... -> agg_m(S_m)
         * Each level aggregates only the already-reduced groups of the level below.
         */
        auto can_chain_rollup = [&]() -> bool {
            if (gsets.size() < 2) {
                return false;
            }
            for (const auto& ae : agg_exprs) {
                if (!ae || ae->type != ExpressionType::BOUND_AGGREGATE) {
                    return false;
                }
                const auto* agg = static_cast<const BoundAggregateExpression*>(ae.get());
                if (agg->is_distinct || agg->children.size() != 1) {
                    return false;
                }
                std::string fn = agg->function_name;
                std::transform(fn.begin(), fn.end(), fn.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (fn != "sum" && fn != "min" && fn != "max" && fn != "avg") {
                    return false;
                }
            }
            std::vector<size_t> ord(gsets.size());
            for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
                return gsets[a].size() > gsets[b].size();
            });
            for (size_t k = 1; k < ord.size(); ++k) {
                for (Index r : gsets[ord[k]]) {
                    if (gsets[ord[k - 1]].find(r) == gsets[ord[k - 1]].end()) {
                        return false;
                    }
                }
            }
            return true;
        };

        std::vector<std::string> unified_names;
        std::vector<std::string> unified_keys;
        for (size_t g = 0; g < group_exprs.size(); ++g) {
            unified_names.push_back(group_names[g]);
            unified_keys.push_back(raw_group_keys[g]);
        }
        for (size_t a = 0; a < agg_exprs.size(); ++a) {
            unified_names.push_back(agg_names[a]);
            unified_keys.push_back(raw_agg_keys[a]);
        }
        for (size_t f = 0; f < unique_gfuncs.size(); ++f) {
            unified_names.push_back(unique_gfuncs[f].name);
            unified_keys.push_back(unique_gfuncs[f].raw_key);
        }

        if (can_chain_rollup()) {
            std::vector<size_t> ord(gsets.size());
            for (size_t i = 0; i < gsets.size(); ++i) ord[i] = i;
            std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
                return gsets[a].size() > gsets[b].size();
            });

            struct RollupAggPlan {
                std::string combine_fn; /* "sum", "min", "max" */
                bool is_avg = false;
                size_t sum_idx = 0;
                size_t cnt_idx = 0;
            };
            std::vector<RollupAggPlan> agg_plans(agg_exprs.size());
            size_t n_partial_aggs = 0;
            for (size_t a = 0; a < agg_exprs.size(); ++a) {
                const auto* agg = static_cast<const BoundAggregateExpression*>(agg_exprs[a].get());
                std::string fn = agg->function_name;
                std::transform(fn.begin(), fn.end(), fn.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (fn == "avg") {
                    agg_plans[a].combine_fn = "sum";
                    agg_plans[a].is_avg = true;
                    agg_plans[a].sum_idx = n_partial_aggs++;
                    agg_plans[a].cnt_idx = n_partial_aggs++;
                } else {
                    agg_plans[a].combine_fn = fn;
                    agg_plans[a].is_avg = false;
                    agg_plans[a].sum_idx = n_partial_aggs++;
                }
            }

            const size_t n_levels = ord.size();
            std::vector<std::unique_ptr<LogicalMaterializedCTE>> ctes;
            ctes.reserve(n_levels - 1);
            std::vector<TableIndex> cte_tis(n_levels - 1);
            std::vector<std::string> cte_names(n_levels - 1);
            std::vector<std::vector<std::string>> cte_out_names(n_levels - 1);
            std::vector<size_t> cte_cards(n_levels - 1, 1);
            std::vector<std::vector<ssize_t>> level_group_pos(n_levels, std::vector<ssize_t>(group_exprs.size(), -1));
            std::vector<size_t> level_ngroups(n_levels, 0);
            std::unique_ptr<LogicalAggregate> last_agg;

            std::map<std::pair<size_t, size_t>, ColumnBinding> empty_bmap;
            for (size_t lvl = 0; lvl < n_levels; ++lvl) {
                const auto& gset = gsets[ord[lvl]];
                auto agg_l = std::make_unique<LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());

                if (lvl == 0) {
                    for (size_t g = 0; g < group_exprs.size(); ++g) {
                        if (gset.find(group_refs[g]) != gset.end()) {
                            level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
                            agg_l->groups.push_back(std::move(group_exprs[g]));
                            agg_l->raw_group_keys.push_back(raw_group_keys[g]);
                            agg_l->group_names.push_back(group_names[g]);
                        }
                    }
                    for (size_t a = 0; a < agg_exprs.size(); ++a) {
                        auto* orig = static_cast<BoundAggregateExpression*>(agg_exprs[a].get());
                        if (agg_plans[a].is_avg) {
                            auto sum_expr = std::make_unique<BoundAggregateExpression>("sum", InvalidOid, false);
                            auto cnt_expr = std::make_unique<BoundAggregateExpression>("count", InvalidOid, false);
                            cnt_expr->children.push_back(CloneExprWithBindingMap(orig->children[0].get(), empty_bmap));
                            sum_expr->children.push_back(std::move(orig->children[0]));
                            agg_l->expressions.push_back(std::move(sum_expr));
                            agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__sum");
                            agg_l->aggregate_names.push_back(agg_names[a] + "__sum");
                            agg_l->expressions.push_back(std::move(cnt_expr));
                            agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
                            agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
                        } else {
                            agg_l->expressions.push_back(std::move(agg_exprs[a]));
                            agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a]);
                            agg_l->aggregate_names.push_back(agg_names[a]);
                        }
                    }
                    agg_l->children.push_back(std::move(input));
                    if (agg_l->groups.empty()) {
                        agg_l->estimated_cardinality = 1;
                    } else {
                        PropagateUnaryCardinality(*agg_l);
                    }
                } else {
                    const size_t prev = lvl - 1;
                    TableIndex scan_ti = GenerateTableIndex();
                    auto prev_ref = std::make_unique<LogicalCTERef>(scan_ti, cte_tis[prev], cte_names[prev]);
                    prev_ref->output_names = cte_out_names[prev];
                    prev_ref->estimated_cardinality = cte_cards[prev];

                    for (size_t g = 0; g < group_exprs.size(); ++g) {
                        if (gset.find(group_refs[g]) != gset.end()) {
                            const size_t prev_col = static_cast<size_t>(level_group_pos[prev][g]);
                            level_group_pos[lvl][g] = static_cast<ssize_t>(agg_l->groups.size());
                            agg_l->groups.push_back(std::make_unique<BoundColumnRefExpression>(
                                ColumnBinding{scan_ti, ProjectionIndex{prev_col}}, "rollup", group_names[g]));
                            agg_l->raw_group_keys.push_back(raw_group_keys[g]);
                            agg_l->group_names.push_back(group_names[g]);
                        }
                    }
                    const size_t prev_agg_base = level_ngroups[prev];
                    for (size_t a = 0; a < agg_exprs.size(); ++a) {
                        const auto& plan = agg_plans[a];
                        auto comb = std::make_unique<BoundAggregateExpression>(plan.combine_fn, InvalidOid, false);
                        comb->children.push_back(std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{scan_ti, ProjectionIndex{prev_agg_base + plan.sum_idx}},
                            "rollup",
                            plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a]));
                        agg_l->expressions.push_back(std::move(comb));
                        agg_l->raw_aggregate_keys.push_back(
                            plan.is_avg ? (raw_agg_keys[a] + "__sum") : raw_agg_keys[a]);
                        agg_l->aggregate_names.push_back(
                            plan.is_avg ? (agg_names[a] + "__sum") : agg_names[a]);
                        if (plan.is_avg) {
                            auto cnt_comb = std::make_unique<BoundAggregateExpression>("sum", InvalidOid, false);
                            cnt_comb->children.push_back(std::make_unique<BoundColumnRefExpression>(
                                ColumnBinding{scan_ti, ProjectionIndex{prev_agg_base + plan.cnt_idx}},
                                "rollup",
                                agg_names[a] + "__cnt"));
                            agg_l->expressions.push_back(std::move(cnt_comb));
                            agg_l->raw_aggregate_keys.push_back(raw_agg_keys[a] + "__cnt");
                            agg_l->aggregate_names.push_back(agg_names[a] + "__cnt");
                        }
                    }
                    agg_l->children.push_back(std::move(prev_ref));
                    if (agg_l->groups.empty()) {
                        agg_l->estimated_cardinality = 1;
                    } else {
                        agg_l->estimated_cardinality = std::max<size_t>(1, cte_cards[prev] / 4);
                    }
                }

                level_ngroups[lvl] = agg_l->groups.size();
                if (lvl + 1 < n_levels) {
                    auto mat_proj = std::make_unique<LogicalProjection>(GenerateTableIndex());
                    for (size_t k = 0; k < agg_l->groups.size(); ++k) {
                        mat_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{agg_l->group_index, ProjectionIndex{k}},
                            "group",
                            agg_l->group_names[k]));
                        mat_proj->output_names.push_back(agg_l->group_names[k]);
                    }
                    for (size_t k = 0; k < agg_l->expressions.size(); ++k) {
                        mat_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{agg_l->aggregate_index, ProjectionIndex{k}},
                            "agg",
                            agg_l->aggregate_names[k]));
                        mat_proj->output_names.push_back(agg_l->aggregate_names[k]);
                    }
                    if (mat_proj->expressions.empty()) {
                        mat_proj->expressions.push_back(std::make_unique<BoundConstantExpression>("1", false, INT4OID, -1));
                        mat_proj->output_names.push_back("__dummy");
                    }
                    mat_proj->estimated_cardinality = agg_l->estimated_cardinality;
                    mat_proj->children.push_back(std::move(agg_l));

                    TableIndex cte_ti = GenerateTableIndex();
                    std::string cte_name = "__yaap_rollup_" + std::to_string(cte_ti.index);
                    auto cte_l = std::make_unique<LogicalMaterializedCTE>(cte_ti, cte_name);
                    cte_l->output_names = mat_proj->output_names;
                    for (size_t k = 0; k < mat_proj->expressions.size(); ++k) {
                        cte_l->output_bindings.push_back(ColumnBinding{mat_proj->table_index, ProjectionIndex{k}});
                    }
                    cte_tis[lvl] = cte_ti;
                    cte_names[lvl] = cte_name;
                    cte_out_names[lvl] = cte_l->output_names;
                    cte_cards[lvl] = mat_proj->estimated_cardinality;
                    cte_l->children.push_back(std::move(mat_proj));
                    ctes.push_back(std::move(cte_l));
                } else {
                    last_agg = std::move(agg_l);
                }
            }

            std::unique_ptr<LogicalOperator> union_tree;
            for (size_t lvl = 0; lvl < n_levels; ++lvl) {
                const auto& gset = gsets[ord[lvl]];
                auto proj_s = std::make_unique<LogicalProjection>(GenerateTableIndex());
                std::unique_ptr<LogicalOperator> branch_in;
                TableIndex grp_ti{};
                TableIndex agg_ti{};
                size_t agg_col_offset = 0;

                if (lvl + 1 < n_levels) {
                    TableIndex scan_ti = GenerateTableIndex();
                    auto cte_ref = std::make_unique<LogicalCTERef>(scan_ti, cte_tis[lvl], cte_names[lvl]);
                    cte_ref->output_names = cte_out_names[lvl];
                    cte_ref->estimated_cardinality = cte_cards[lvl];
                    grp_ti = scan_ti;
                    agg_ti = scan_ti;
                    agg_col_offset = level_ngroups[lvl];
                    branch_in = std::move(cte_ref);
                } else {
                    grp_ti = last_agg->group_index;
                    agg_ti = last_agg->aggregate_index;
                    agg_col_offset = 0;
                    branch_in = std::move(last_agg);
                }

                for (size_t g = 0; g < group_exprs.size(); ++g) {
                    if (level_group_pos[lvl][g] >= 0) {
                        proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{grp_ti, ProjectionIndex{static_cast<size_t>(level_group_pos[lvl][g])}},
                            "group",
                            group_names[g]));
                    } else {
                        proj_s->expressions.push_back(std::make_unique<BoundConstantExpression>(
                            "NULL", true, group_type_oids[g], group_typmods[g]));
                    }
                }
                for (size_t a = 0; a < agg_exprs.size(); ++a) {
                    const auto& plan = agg_plans[a];
                    if (plan.is_avg) {
                        auto sum_ref = std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.sum_idx}},
                            "agg",
                            agg_names[a] + "__sum");
                        auto cnt_ref = std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.cnt_idx}},
                            "agg",
                            agg_names[a] + "__cnt");
                        auto nullif_fn = std::make_unique<BoundFunctionExpression>("nullif", InvalidOid);
                        nullif_fn->children.push_back(std::move(cnt_ref));
                        nullif_fn->children.push_back(std::make_unique<BoundConstantExpression>("0", false, INT8OID, -1));
                        auto div_fn = std::make_unique<BoundFunctionExpression>("/", InvalidOid);
                        div_fn->children.push_back(std::move(sum_ref));
                        div_fn->children.push_back(std::move(nullif_fn));
                        proj_s->expressions.push_back(std::move(div_fn));
                    } else {
                        proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                            ColumnBinding{agg_ti, ProjectionIndex{agg_col_offset + plan.sum_idx}},
                            "agg",
                            agg_names[a]));
                    }
                }
                for (size_t f = 0; f < unique_gfuncs.size(); ++f) {
                    int64_t mask_val = 0;
                    for (Index r : unique_gfuncs[f].refs) {
                        mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
                    }
                    proj_s->expressions.push_back(std::make_unique<BoundConstantExpression>(
                        std::to_string(mask_val), false, INT4OID, -1));
                }
                proj_s->output_names = unified_names;
                proj_s->children.push_back(std::move(branch_in));
                PropagateUnaryCardinality(*proj_s);

                if (!union_tree) {
                    union_tree = std::move(proj_s);
                } else {
                    auto setop = std::make_unique<LogicalSetOperation>(GenerateTableIndex(), SetOperationType::UNION, true);
                    setop->output_names = unified_names;
                    const size_t card = union_tree->estimated_cardinality + proj_s->estimated_cardinality;
                    setop->children.push_back(std::move(union_tree));
                    setop->children.push_back(std::move(proj_s));
                    setop->estimated_cardinality = card;
                    union_tree = std::move(setop);
                }
            }

            if (union_tree->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
                static_cast<LogicalSetOperation*>(union_tree.get())->output_semantic_keys = unified_keys;
            } else if (union_tree->type == LogicalOperatorType::LOGICAL_PROJECTION) {
                static_cast<LogicalProjection*>(union_tree.get())->output_semantic_keys = unified_keys;
            }

            std::unique_ptr<LogicalOperator> wrapped = std::move(union_tree);
            for (size_t i = ctes.size(); i > 0; --i) {
                auto& cte_node = ctes[i - 1];
                cte_node->estimated_cardinality = wrapped->estimated_cardinality;
                cte_node->children.push_back(std::move(wrapped));
                wrapped = std::move(cte_node);
            }
            return wrapped;
        }

        /* General GROUPING SETS fallback: materialize input once in a CTE. */
        std::vector<const BoundColumnRefExpression*> input_refs;
        std::set<std::pair<size_t, size_t>> seen_input_refs;
        for (const auto& ge : group_exprs) {
            CollectExprColRefs(ge.get(), input_refs, seen_input_refs);
        }
        for (const auto& ae : agg_exprs) {
            CollectExprColRefs(ae.get(), input_refs, seen_input_refs);
        }

        auto input_proj = std::make_unique<LogicalProjection>(GenerateTableIndex());
        if (input_refs.empty()) {
            input_proj->expressions.push_back(std::make_unique<BoundConstantExpression>("1", false, INT4OID, -1));
            input_proj->output_names.push_back("__dummy");
        } else {
            for (const auto* ref : input_refs) {
                auto copy = std::make_unique<BoundColumnRefExpression>(ref->binding, ref->table_name, ref->column_name);
                copy->not_null = ref->not_null;
                input_proj->output_names.push_back(
                    ref->column_name.empty() ? "col" + std::to_string(input_proj->output_names.size() + 1) : ref->column_name);
                input_proj->expressions.push_back(std::move(copy));
            }
        }
        input_proj->children.push_back(std::move(input));
        PropagateUnaryCardinality(*input_proj);

        TableIndex cte_ti = GenerateTableIndex();
        std::string cte_name = "__yaap_gset_" + std::to_string(cte_ti.index);
        auto cte = std::make_unique<LogicalMaterializedCTE>(cte_ti, cte_name);
        cte->output_names = input_proj->output_names;
        for (size_t k = 0; k < input_proj->expressions.size(); ++k) {
            cte->output_bindings.push_back(ColumnBinding{input_proj->table_index, ProjectionIndex{k}});
        }
        const size_t cte_card = input_proj->estimated_cardinality;
        cte->children.push_back(std::move(input_proj));

        std::unique_ptr<LogicalOperator> union_tree;
        for (size_t s = 0; s < gsets.size(); ++s) {
            const auto& gset = gsets[s];
            TableIndex scan_ti = GenerateTableIndex();
            auto cte_ref = std::make_unique<LogicalCTERef>(scan_ti, cte_ti, cte_name);
            cte_ref->output_names = cte->output_names;
            cte_ref->estimated_cardinality = cte_card;

            std::map<std::pair<size_t, size_t>, ColumnBinding> bmap;
            for (size_t k = 0; k < input_refs.size(); ++k) {
                bmap[{input_refs[k]->binding.table_index.index, input_refs[k]->binding.column_index.index}] =
                    ColumnBinding{scan_ti, ProjectionIndex{k}};
            }

            auto agg_s = std::make_unique<LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());
            std::vector<ssize_t> group_pos(group_exprs.size(), -1);
            for (size_t g = 0; g < group_exprs.size(); ++g) {
                if (gset.find(group_refs[g]) != gset.end()) {
                    group_pos[g] = static_cast<ssize_t>(agg_s->groups.size());
                    agg_s->groups.push_back(CloneExprWithBindingMap(group_exprs[g].get(), bmap));
                    agg_s->raw_group_keys.push_back(raw_group_keys[g]);
                    agg_s->group_names.push_back(group_names[g]);
                }
            }
            for (size_t a = 0; a < agg_exprs.size(); ++a) {
                agg_s->expressions.push_back(CloneExprWithBindingMap(agg_exprs[a].get(), bmap));
                agg_s->raw_aggregate_keys.push_back(raw_agg_keys[a]);
                agg_s->aggregate_names.push_back(agg_names[a]);
            }
            agg_s->children.push_back(std::move(cte_ref));
            if (agg_s->groups.empty()) {
                agg_s->estimated_cardinality = 1;
            } else {
                PropagateUnaryCardinality(*agg_s);
            }

            auto proj_s = std::make_unique<LogicalProjection>(GenerateTableIndex());
            for (size_t g = 0; g < group_exprs.size(); ++g) {
                if (group_pos[g] >= 0) {
                    proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                        ColumnBinding{agg_s->group_index, ProjectionIndex{static_cast<size_t>(group_pos[g])}},
                        "group",
                        group_names[g]));
                } else {
                    proj_s->expressions.push_back(std::make_unique<BoundConstantExpression>(
                        "NULL", true, group_type_oids[g], group_typmods[g]));
                }
            }
            for (size_t a = 0; a < agg_exprs.size(); ++a) {
                proj_s->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                    ColumnBinding{agg_s->aggregate_index, ProjectionIndex{a}},
                    "agg",
                    agg_names[a]));
            }
            for (size_t f = 0; f < unique_gfuncs.size(); ++f) {
                int64_t mask_val = 0;
                for (Index r : unique_gfuncs[f].refs) {
                    mask_val = (mask_val << 1) | (gset.find(r) != gset.end() ? 0 : 1);
                }
                proj_s->expressions.push_back(std::make_unique<BoundConstantExpression>(
                    std::to_string(mask_val), false, INT4OID, -1));
            }
            proj_s->output_names = unified_names;
            proj_s->children.push_back(std::move(agg_s));
            PropagateUnaryCardinality(*proj_s);

            if (!union_tree) {
                union_tree = std::move(proj_s);
            } else {
                auto setop = std::make_unique<LogicalSetOperation>(GenerateTableIndex(), SetOperationType::UNION, true);
                setop->output_names = unified_names;
                const size_t card = union_tree->estimated_cardinality + proj_s->estimated_cardinality;
                setop->children.push_back(std::move(union_tree));
                setop->children.push_back(std::move(proj_s));
                setop->estimated_cardinality = card;
                union_tree = std::move(setop);
            }
        }

        if (union_tree->type == LogicalOperatorType::LOGICAL_SET_OPERATION) {
            static_cast<LogicalSetOperation*>(union_tree.get())->output_semantic_keys = unified_keys;
        } else if (union_tree->type == LogicalOperatorType::LOGICAL_PROJECTION) {
            static_cast<LogicalProjection*>(union_tree.get())->output_semantic_keys = unified_keys;
        }
        cte->estimated_cardinality = union_tree->estimated_cardinality;
        cte->children.push_back(std::move(union_tree));
        return cte;
    }

    auto aggregate = std::make_unique<LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());

    ListCell* lc;
    foreach(lc, pg_query->groupClause) {
        SortGroupClause* sgc = (SortGroupClause*)lfirst(lc);
        TargetEntry* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
        if (!tle) {
            throw std::runtime_error("Group reference not found in targetList");
        }
        auto group_expr = TranslateExpression((::Node*)tle->expr);
        const std::string raw_group_key = ExpressionSemanticKey(group_expr.get());
        PromoteScalarSubqueryExpression(group_expr, input, *this);
        aggregate->groups.push_back(std::move(group_expr));
        aggregate->raw_group_keys.push_back(raw_group_key);
        aggregate->group_names.push_back(
            tle->resname ? tle->resname : DerivedColumnName(aggregate->groups.back().get(), aggregate->group_names.size()));
    }

    auto aggrefs = CollectQueryAggregates(pg_query);
	std::set<std::string> aggregate_fingerprints;
    for (auto *aggref : aggrefs) {
		auto aggregate_expr = TranslateExpression(reinterpret_cast<::Node *>(aggref));
		const std::string raw_fingerprint = ExpressionSemanticKey(aggregate_expr.get());
		if (!aggregate_fingerprints.insert(raw_fingerprint).second) {
			continue;
		}
        PromoteScalarSubqueryExpression(aggregate_expr, input, *this);
		aggregate->expressions.push_back(std::move(aggregate_expr));
        aggregate->raw_aggregate_keys.push_back(raw_fingerprint);
        aggregate->aggregate_names.push_back(
            DerivedColumnName(aggregate->expressions.back().get(), aggregate->aggregate_names.size()));
    }

    aggregate->children.push_back(std::move(input));
    if (aggregate->groups.empty()) {
        aggregate->estimated_cardinality = 1;
    } else {
        PropagateUnaryCardinality(*aggregate);
    }
    return aggregate;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateHaving(::Query* pg_query,
                                                                std::unique_ptr<LogicalOperator> input) {
    if (pg_query->havingQual == nullptr) {
        return input;
    }

    auto having_filter = std::make_unique<LogicalFilter>();
    auto having_expr = TranslateExpression(pg_query->havingQual);
    if (!having_expr) {
        throw std::runtime_error("Failed to translate HAVING condition");
    }
    having_expr = RewriteToProducedBinding(input.get(), std::move(having_expr));
    PromoteScalarSubqueryExpression(having_expr, input, *this);
    having_filter->expressions.push_back(std::move(having_expr));
    having_filter->children.push_back(std::move(input));
    PropagateUnaryCardinality(*having_filter);
    return having_filter;
}

static void CollectWindowFuncsInNode(::Node* node,
                                     const std::string& top_name,
                                     std::vector<std::pair<::WindowFunc*, std::string>>& out) {
    if (!node) return;
    if (IsA(node, WindowFunc)) {
        out.emplace_back((::WindowFunc*)node, top_name);
        return;
    }
    if (IsA(node, OpExpr)) {
        ListCell* lc;
        foreach(lc, ((OpExpr*)node)->args)
            CollectWindowFuncsInNode((::Node*)lfirst(lc), std::string{}, out);
    } else if (IsA(node, FuncExpr)) {
        ListCell* lc;
        foreach(lc, ((FuncExpr*)node)->args)
            CollectWindowFuncsInNode((::Node*)lfirst(lc), std::string{}, out);
    } else if (IsA(node, CaseExpr)) {
        auto* ce = (CaseExpr*)node;
        CollectWindowFuncsInNode((::Node*)ce->arg, std::string{}, out);
        ListCell* lc;
        foreach(lc, ce->args) {
            auto* cw = (CaseWhen*)lfirst(lc);
            CollectWindowFuncsInNode((::Node*)cw->expr, std::string{}, out);
            CollectWindowFuncsInNode((::Node*)cw->result, std::string{}, out);
        }
        CollectWindowFuncsInNode((::Node*)ce->defresult, std::string{}, out);
    } else if (IsA(node, CoalesceExpr)) {
        ListCell* lc;
        foreach(lc, ((CoalesceExpr*)node)->args)
            CollectWindowFuncsInNode((::Node*)lfirst(lc), std::string{}, out);
    } else if (IsA(node, BoolExpr)) {
        ListCell* lc;
        foreach(lc, ((BoolExpr*)node)->args)
            CollectWindowFuncsInNode((::Node*)lfirst(lc), std::string{}, out);
    } else if (IsA(node, RelabelType)) {
        CollectWindowFuncsInNode((::Node*)((RelabelType*)node)->arg, top_name, out);
    } else if (IsA(node, NullTest)) {
        CollectWindowFuncsInNode((::Node*)((NullTest*)node)->arg, std::string{}, out);
    } else if (IsA(node, NullIfExpr)) {
        ListCell* lc;
        foreach(lc, ((OpExpr*)node)->args)
            CollectWindowFuncsInNode((::Node*)lfirst(lc), std::string{}, out);
    }
}

static bool ExtractFrameOffsetConst(::Node* offset_node, int64_t& out_val) {
    if (!offset_node) return false;
    for (;;) {
        if (IsA(offset_node, RelabelType)) {
            offset_node = (::Node*)((RelabelType*)offset_node)->arg;
            continue;
        }
        if (IsA(offset_node, CoerceViaIO)) {
            offset_node = (::Node*)((CoerceViaIO*)offset_node)->arg;
            continue;
        }
        if (IsA(offset_node, FuncExpr)) {
            auto* fe = (FuncExpr*)offset_node;
            if (list_length(fe->args) == 1 &&
                (fe->funcresulttype == INT2OID || fe->funcresulttype == INT4OID || fe->funcresulttype == INT8OID)) {
                offset_node = (::Node*)linitial(fe->args);
                continue;
            }
        }
        break;
    }
    if (!IsA(offset_node, Const)) return false;
    auto* c = (Const*)offset_node;
    if (c->constisnull) return false;
    switch (c->consttype) {
        case INT2OID: out_val = DatumGetInt16(c->constvalue); return true;
        case INT4OID: out_val = DatumGetInt32(c->constvalue); return true;
        case INT8OID: out_val = DatumGetInt64(c->constvalue); return true;
        default: return false;
    }
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateWindow(::Query* pg_query,
                                                                std::unique_ptr<LogicalOperator> input) {
    if (!pg_query->hasWindowFuncs) {
        return input;
    }

    std::vector<std::pair<::WindowFunc*, std::string>> collected;
    ListCell* lc;
    foreach(lc, pg_query->targetList) {
        TargetEntry* te = (TargetEntry*)lfirst(lc);
        if (!te || !te->expr) continue;
        std::string name = (!te->resjunk && te->resname) ? std::string(te->resname) : std::string{};
        CollectWindowFuncsInNode((::Node*)te->expr, name, collected);
    }

    if (collected.empty()) {
        return input;
    }

    std::vector<Index> winref_order;
    for (const auto& item : collected) {
        if (std::find(winref_order.begin(), winref_order.end(), item.first->winref) == winref_order.end()) {
            winref_order.push_back(item.first->winref);
        }
    }

    for (Index winref : winref_order) {
        auto* window_clause = FindWindowClause(pg_query, winref);
        if (!window_clause) {
            throw std::runtime_error("Window clause not found");
        }

        auto window = std::make_unique<LogicalWindow>(GenerateTableIndex());
        window->winref = winref;

        // Parse frame specification
        const int fopts = window_clause->frameOptions;
        WindowFrameMode frame_mode = (fopts & FRAMEOPTION_ROWS) ? WindowFrameMode::ROWS : WindowFrameMode::RANGE;
        if (fopts & FRAMEOPTION_GROUPS) {
            throw std::runtime_error("Unsupported window frame mode: GROUPS");
        }
        WindowFrameBound frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
        WindowFrameBound frame_end = WindowFrameBound::CURRENT_ROW;
        int64_t start_offset = 0;
        int64_t end_offset = 0;

        if (!(fopts & FRAMEOPTION_NONDEFAULT)) {
            if (window_clause->orderClause == nullptr) {
                frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
                frame_end = WindowFrameBound::UNBOUNDED_FOLLOWING;
            } else {
                frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
                frame_end = WindowFrameBound::CURRENT_ROW;
            }
        } else {
            if (fopts & FRAMEOPTION_START_UNBOUNDED_PRECEDING) {
                frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
            } else if (fopts & FRAMEOPTION_START_OFFSET_PRECEDING) {
                frame_start = WindowFrameBound::OFFSET_PRECEDING;
                if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
                    throw std::runtime_error("Unsupported window frame start offset");
            } else if (fopts & FRAMEOPTION_START_CURRENT_ROW) {
                frame_start = WindowFrameBound::CURRENT_ROW;
            } else if (fopts & FRAMEOPTION_START_OFFSET_FOLLOWING) {
                frame_start = WindowFrameBound::OFFSET_FOLLOWING;
                if (!ExtractFrameOffsetConst(window_clause->startOffset, start_offset))
                    throw std::runtime_error("Unsupported window frame start offset");
            }

            if (fopts & FRAMEOPTION_END_UNBOUNDED_FOLLOWING) {
                frame_end = WindowFrameBound::UNBOUNDED_FOLLOWING;
            } else if (fopts & FRAMEOPTION_END_OFFSET_PRECEDING) {
                frame_end = WindowFrameBound::OFFSET_PRECEDING;
                if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
                    throw std::runtime_error("Unsupported window frame end offset");
            } else if (fopts & FRAMEOPTION_END_CURRENT_ROW) {
                frame_end = WindowFrameBound::CURRENT_ROW;
            } else if (fopts & FRAMEOPTION_END_OFFSET_FOLLOWING) {
                frame_end = WindowFrameBound::OFFSET_FOLLOWING;
                if (!ExtractFrameOffsetConst(window_clause->endOffset, end_offset))
                    throw std::runtime_error("Unsupported window frame end offset");
            }
        }

        foreach(lc, window_clause->partitionClause) {
            auto* sgc = (SortGroupClause*)lfirst(lc);
            auto* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (!tle) {
                throw std::runtime_error("Window partition reference not found in targetList");
            }
            auto partition_expr = TranslateExpression((::Node*)tle->expr);
            if (!partition_expr) {
                throw std::runtime_error("Failed to translate window partition expression");
            }
            PromoteScalarSubqueryExpression(partition_expr, input, *this);
            partition_expr = RewriteToProducedBinding(input.get(), std::move(partition_expr));
            window->partitions.push_back(std::move(partition_expr));
        }

        foreach(lc, window_clause->orderClause) {
            auto* sgc = (SortGroupClause*)lfirst(lc);
            auto* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (!tle) {
                throw std::runtime_error("Window order reference not found in targetList");
            }
            OrderByNode order_node;
            order_node.nulls_first = sgc->nulls_first;
            if (OidIsValid(sgc->sortop)) {
                Oid opfamily = InvalidOid;
                Oid opcintype = InvalidOid;
                CompareType cmptype = COMPARE_INVALID;
                if (get_ordering_op_properties(sgc->sortop, &opfamily, &opcintype, &cmptype)) {
                    order_node.ascending = (cmptype == COMPARE_LT);
                }
            }
            order_node.expression = TranslateExpression((::Node*)tle->expr);
            if (!order_node.expression) {
                throw std::runtime_error("Failed to translate window order expression");
            }
            PromoteScalarSubqueryExpression(order_node.expression, input, *this);
            order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
            window->orders.push_back(std::move(order_node));
        }

        for (const auto& item : collected) {
            ::WindowFunc* window_func = item.first;
            if (window_func->winref != winref) continue;
            std::string function_name = get_func_name(window_func->winfnoid);
            if (!IsSupportedWindowFunctionName(function_name)) {
                throw std::runtime_error("Unsupported window function: " + function_name);
            }
            WindowExprNode wnode;
            wnode.function_name = function_name;
            wnode.fn_oid = window_func->winfnoid;
            wnode.return_type_oid = window_func->wintype;
            wnode.output_name = !item.second.empty()
                ? item.second
                : ("window" + std::to_string(window->output_names.size() + 1));
            wnode.frame_mode = frame_mode;
            wnode.frame_start = frame_start;
            wnode.frame_end = frame_end;
            wnode.start_offset = start_offset;
            wnode.end_offset = end_offset;
            ListCell* alc;
            foreach(alc, window_func->args) {
                auto arg_expr = TranslateExpression((::Node*)lfirst(alc));
                if (!arg_expr) {
                    throw std::runtime_error("Failed to translate WindowFunc argument");
                }
                PromoteScalarSubqueryExpression(arg_expr, input, *this);
                arg_expr = RewriteToProducedBinding(input.get(), std::move(arg_expr));
                wnode.args.push_back(std::move(arg_expr));
            }
            // Deduplicate identical window expressions in the same winref
            bool duplicate = false;
            for (const auto& existing : window->window_exprs) {
                if (existing.function_name == wnode.function_name &&
                    existing.args.size() == wnode.args.size()) {
                    bool all_same = true;
                    for (size_t a = 0; a < existing.args.size(); ++a) {
                        if (ExpressionSemanticKey(existing.args[a].get()) !=
                            ExpressionSemanticKey(wnode.args[a].get())) {
                            all_same = false;
                            break;
                        }
                    }
                    if (all_same) { duplicate = true; break; }
                }
            }
            if (duplicate) continue;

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

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateProjection(::Query* pg_query,
                                                                    std::unique_ptr<LogicalOperator> input) {
    if (pg_query->targetList == nullptr) {
        return input;
    }

    auto projection = std::make_unique<LogicalProjection>(GenerateTableIndex());
    ListCell* lc;
    foreach(lc, pg_query->targetList) {
        TargetEntry* te = (TargetEntry*)lfirst(lc);
        if (te->resjunk) {
            continue;
        }

        auto proj_expr = TranslateExpression((::Node*)te->expr);
        if (!proj_expr) {
            throw std::runtime_error("Failed to translate projection expression");
        }
        proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
        PromoteScalarSubqueryExpression(proj_expr, input, *this);
        projection->expressions.push_back(std::move(proj_expr));
        projection->output_names.push_back(
            te->resname ? te->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
    }

    if (pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr) {
        std::vector<TargetEntry *> seen_junk;
        foreach(lc, pg_query->sortClause) {
            auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
            auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
            if (tle == nullptr || !tle->resjunk) {
                continue;
            }
            bool dup = false;
            for (TargetEntry *prev : seen_junk) {
                if (prev == tle) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            seen_junk.push_back(tle);
            auto proj_expr = TranslateExpression((::Node*)tle->expr);
            if (!proj_expr) {
                throw std::runtime_error("Failed to translate sort-junk projection expression");
            }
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

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateDistinct(::Query* pg_query,
                                                                  std::unique_ptr<LogicalOperator> input) {
    if (pg_query->distinctClause == nullptr) {
        return input;
    }
    if (pg_query->hasDistinctOn) {
        throw std::runtime_error("DISTINCT ON is not supported");
    }

    auto distinct = std::make_unique<LogicalDistinct>();
    ListCell* lc;
    foreach(lc, pg_query->distinctClause) {
        SortGroupClause* sgc = (SortGroupClause*)lfirst(lc);
        TargetEntry* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
        if (!tle) {
            throw std::runtime_error("Distinct reference not found in targetList");
        }

        auto distinct_expr = TranslateExpression((::Node*)tle->expr);
        if (!distinct_expr) {
            throw std::runtime_error("Failed to translate DISTINCT expression");
        }
        PromoteScalarSubqueryExpression(distinct_expr, input, *this);
        distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr));
        distinct->expressions.push_back(std::move(distinct_expr));
    }

    distinct->children.push_back(std::move(input));
    PropagateUnaryCardinality(*distinct);
    return distinct;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateOrder(::Query* pg_query,
                                                               std::unique_ptr<LogicalOperator> input) {
    if (pg_query->sortClause == nullptr) {
        return input;
    }

    auto order_op = std::make_unique<LogicalOrder>();

    ListCell* lc;
    foreach(lc, pg_query->sortClause) {
        SortGroupClause* sgc = (SortGroupClause*)lfirst(lc);
        TargetEntry* tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
        if (!tle) {
            throw std::runtime_error("Sort reference not found in targetList");
        }

        OrderByNode order_node;
        order_node.nulls_first = sgc->nulls_first;
        if (OidIsValid(sgc->sortop)) {
            Oid opfamily = InvalidOid;
            Oid opcintype = InvalidOid;
            CompareType cmptype = COMPARE_INVALID;
            if (get_ordering_op_properties(sgc->sortop, &opfamily, &opcintype, &cmptype)) {
                order_node.ascending = (cmptype == COMPARE_LT);
            }
        }
        if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression)) {
            order_node.expression = TranslateExpression((::Node*)tle->expr);
            if (!order_node.expression) {
                throw std::runtime_error("Failed to translate order by expression");
            }
            PromoteScalarSubqueryExpression(order_node.expression, input, *this);
            order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
        }
        order_op->orders.push_back(std::move(order_node));
    }

    order_op->children.push_back(std::move(input));
    PropagateUnaryCardinality(*order_op);
    return order_op;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslateLimit(::Query* pg_query,
                                                               std::unique_ptr<LogicalOperator> input) {
    if (pg_query->limitCount == nullptr && pg_query->limitOffset == nullptr) {
        return input;
    }

    auto limit = std::make_unique<LogicalLimit>();
    if (pg_query->limitCount != nullptr) {
        limit->limit_count = TranslateExpression((::Node*)pg_query->limitCount);
        if (!limit->limit_count) {
            throw std::runtime_error("Failed to translate LIMIT count");
        }
    }
    if (pg_query->limitOffset != nullptr) {
        limit->limit_offset = TranslateExpression((::Node*)pg_query->limitOffset);
        if (!limit->limit_offset) {
            throw std::runtime_error("Failed to translate LIMIT offset");
        }
    }

    limit->children.push_back(std::move(input));
    PropagateUnaryCardinality(*limit);
    return limit;
}

std::unique_ptr<LogicalOperator> YaapAdapter::TranslatePGQuery(::Query* pg_query) {
    rtable_ = pg_query->rtable;
    std::vector<::CommonTableExpr*> current_cte_scope;
    ListCell* cte_lc;
    foreach(cte_lc, pg_query->cteList) {
        current_cte_scope.push_back((CommonTableExpr*)lfirst(cte_lc));
    }
    cte_scopes_.push_back(std::move(current_cte_scope));

    if (pg_query->commandType != CMD_SELECT) {
        throw std::runtime_error("Only SELECT is supported");
    }
    if (!pg_query->jointree) {
        throw std::runtime_error("Query missing jointree");
    }
    
    std::unique_ptr<LogicalOperator> plan;
    if (pg_query->setOperations != nullptr) {
        plan = TranslateSetOperation(pg_query, pg_query->setOperations);
    } else {
        if (pg_query->jointree->fromlist == nullptr || list_length(pg_query->jointree->fromlist) == 0) {
            bool has_scalar_sublink = false;
            if (pg_query->jointree->quals == nullptr &&
                !pg_query->hasAggs &&
                !pg_query->hasWindowFuncs &&
                pg_query->groupClause == nullptr &&
                pg_query->targetList != nullptr) {
                std::function<bool(::Node*)> find_sublink = [&](::Node* n) -> bool {
                    if (!n) return false;
                    if (IsA(n, SubLink)) {
                        auto* sl = (SubLink*)n;
                        return sl->subLinkType == EXPR_SUBLINK;
                    }
                    if (IsA(n, OpExpr)) {
                        ListCell* c;
                        foreach(c, ((OpExpr*)n)->args) if (find_sublink((::Node*)lfirst(c))) return true;
                    } else if (IsA(n, FuncExpr)) {
                        ListCell* c;
                        foreach(c, ((FuncExpr*)n)->args) if (find_sublink((::Node*)lfirst(c))) return true;
                    } else if (IsA(n, CoalesceExpr)) {
                        ListCell* c;
                        foreach(c, ((CoalesceExpr*)n)->args) if (find_sublink((::Node*)lfirst(c))) return true;
                    } else if (IsA(n, RelabelType)) {
                        return find_sublink((::Node*)((RelabelType*)n)->arg);
                    } else if (IsA(n, CoerceViaIO)) {
                        return find_sublink((::Node*)((CoerceViaIO*)n)->arg);
                    }
                    return false;
                };
                ListCell* tlc;
                foreach(tlc, pg_query->targetList) {
                    auto* te = (TargetEntry*)lfirst(tlc);
                    if (te && !te->resjunk && find_sublink((::Node*)te->expr)) {
                        has_scalar_sublink = true;
                        break;
                    }
                }
            }
            if (!has_scalar_sublink) {
                throw std::runtime_error("Unsupported query shape: empty FROM list");
            }
        } else {
            plan = TranslateFromExprList(pg_query->jointree->fromlist);
            if (!plan) {
                 throw std::runtime_error("Failed to translate FROM list");
            }
        }
    }

    // 2. Translate WHERE
    if (pg_query->jointree->quals != nullptr) {
        auto filter_expr = TranslateExpression(pg_query->jointree->quals);
        if (!filter_expr) {
             throw std::runtime_error("Failed to translate WHERE condition");
        }
        std::vector<std::unique_ptr<Expression>> where_filters;
        std::function<void(std::unique_ptr<Expression>)> flatten_where_and =
            [&](std::unique_ptr<Expression> expr) {
                if (expr && expr->type == ExpressionType::BOUND_CONJUNCTION &&
                    static_cast<BoundConjunctionExpression*>(expr.get())->bool_expr_type == 0) {
                    auto* conjunction = static_cast<BoundConjunctionExpression*>(expr.get());
                    for (auto& child : conjunction->children) {
                        flatten_where_and(std::move(child));
                    }
                    return;
                }
                if (expr) {
                    where_filters.push_back(std::move(expr));
                }
            };
        flatten_where_and(std::move(filter_expr));

        std::vector<std::unique_ptr<Expression>> remaining_filters;
        for (auto& where_expr : where_filters) {
            auto* top_level_subquery = ExtractTopLevelSubquery(where_expr.get());
            if (top_level_subquery) {
                bool negated = IsNotConjunction(where_expr.get());
                plan = BuildDependentJoin(*this, std::move(plan), top_level_subquery, negated);
                continue;
            }
            PromoteScalarSubqueryExpression(where_expr, plan, *this);
            remaining_filters.push_back(std::move(where_expr));
        }

        if (!remaining_filters.empty()) {
            auto where_filter = std::make_unique<LogicalFilter>();
            where_filter->expressions = std::move(remaining_filters);
            where_filter->children.push_back(std::move(plan));
            PropagateUnaryCardinality(*where_filter);
            plan = std::move(where_filter);
        }
    }

    plan = TranslateAggregate(pg_query, std::move(plan));
    plan = TranslateHaving(pg_query, std::move(plan));
    plan = TranslateWindow(pg_query, std::move(plan));
    plan = TranslateProjection(pg_query, std::move(plan));
    LogicalProjection *inner_proj =
        (plan != nullptr && plan->type == LogicalOperatorType::LOGICAL_PROJECTION)
            ? static_cast<LogicalProjection *>(plan.get())
            : nullptr;
    size_t visible_proj_count = 0;
    if (pg_query->targetList != nullptr) {
        ListCell *vlc = nullptr;
        foreach(vlc, pg_query->targetList) {
            auto *te = reinterpret_cast<TargetEntry *>(lfirst(vlc));
            if (te != nullptr && !te->resjunk) {
                ++visible_proj_count;
            }
        }
    }
    const bool need_strip_sort_junk =
        inner_proj != nullptr &&
        visible_proj_count > 0 &&
        inner_proj->expressions.size() > visible_proj_count;
    const TableIndex inner_proj_table = inner_proj != nullptr ? inner_proj->table_index : TableIndex{0};
    std::vector<std::string> visible_names;
    if (need_strip_sort_junk) {
        visible_names.assign(inner_proj->output_names.begin(),
                             inner_proj->output_names.begin() + static_cast<ptrdiff_t>(visible_proj_count));
    }
    plan = TranslateDistinct(pg_query, std::move(plan));
    plan = TranslateOrder(pg_query, std::move(plan));
    plan = TranslateLimit(pg_query, std::move(plan));

    if (need_strip_sort_junk) {
        auto outer_proj = std::make_unique<LogicalProjection>(GenerateTableIndex());
        for (size_t i = 0; i < visible_proj_count; ++i) {
            outer_proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                ColumnBinding{inner_proj_table, ProjectionIndex{i}},
                "proj",
                visible_names[i]));
            outer_proj->output_names.push_back(visible_names[i]);
        }
        outer_proj->children.push_back(std::move(plan));
        PropagateUnaryCardinality(*outer_proj);
        plan = std::move(outer_proj);
    }

    return plan;
}

} // namespace yaap
