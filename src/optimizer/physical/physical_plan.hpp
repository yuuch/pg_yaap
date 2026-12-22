#pragma once

#include <memory>
#include <set>
#include <vector>

#include "optimizer/access_path.hpp"
#include "optimizer/logical_operator.hpp"

namespace yaap {

enum class PhysicalOperatorType {
    TABLE_SCAN,
    DUMMY_SCAN,
    VALUES_SCAN,
    PROJECTION,
    FILTER,
    DISTINCT,
    SET_OPERATION,
    LIMIT,
    EXPAND_ROWS,
    WINDOW,
    HASH_JOIN,
    DELIM_SCAN,
    MATERIALIZED_CTE,
    RECURSIVE_CTE,
    CTE_SCAN,
    CROSS_PRODUCT,
    HASH_GROUP_BY,
    ORDER_BY
};

class PhysicalOperator {
public:
    struct OutputColumn {
        ColumnBinding binding;
        std::string table_name;
        std::string column_name;
        core::LogicalType logical_type = core::LogicalType::Invalid();
    };

    PhysicalOperatorType type;
    size_t estimated_cardinality;
    std::vector<OutputColumn> outputs;
    std::vector<std::unique_ptr<PhysicalOperator>> children;
    // Every physical node owns all Expression ASTs it references.
    std::vector<std::unique_ptr<Expression>> expression_storage;

    Expression *OwnExpression(std::unique_ptr<Expression> expr) {
        if (!expr)
            return nullptr;
        expression_storage.push_back(std::move(expr));
        return expression_storage.back().get();
    }

    std::vector<Expression *> OwnExpressions(std::vector<std::unique_ptr<Expression>> &exprs) {
        std::vector<Expression *> out;
        out.reserve(exprs.size());
        expression_storage.reserve(expression_storage.size() + exprs.size());
        for (auto &expr : exprs) {
            out.push_back(OwnExpression(std::move(expr)));
        }
        return out;
    }

    virtual ~PhysicalOperator() = default;

protected:
    PhysicalOperator(PhysicalOperatorType type, size_t estimated_cardinality)
        : type(type), estimated_cardinality(estimated_cardinality) {}
};

class PhysicalTableScan : public PhysicalOperator {
public:
    TableIndex table_index;
    int host_rtindex;
    unsigned int relid;
    std::string table_name;
    std::vector<ColumnTypeInfo> column_types;
    std::vector<ProjectionIndex> projected_columns;
    std::vector<Expression*> filters;
    bool is_partitioned = false;
    std::vector<PartitionLeafSpec> partitions;
    TableSampleSpec tablesample;
    TableAccessPath access_path;

    PhysicalTableScan(TableIndex table_index, int host_rtindex, unsigned int relid, std::string table_name,
                      std::vector<ColumnTypeInfo> column_types,
                      std::vector<ProjectionIndex> projected_columns,
                      std::vector<Expression*> filters, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::TABLE_SCAN, estimated_cardinality),
          table_index(table_index), host_rtindex(host_rtindex), relid(relid), table_name(std::move(table_name)),
          column_types(std::move(column_types)), projected_columns(std::move(projected_columns)),
          filters(std::move(filters)) {}
};

class PhysicalDummyScan : public PhysicalOperator {
public:
    TableIndex table_index;

    PhysicalDummyScan(TableIndex table_index, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::DUMMY_SCAN, estimated_cardinality),
          table_index(table_index) {
        outputs.push_back(OutputColumn{
            ColumnBinding{table_index, ProjectionIndex{0}},
            "dummy",
            "__yaap_dummy",
            core::LogicalType::Boolean()});
    }
};

class PhysicalValuesScan : public PhysicalOperator {
public:
    TableIndex table_index;
    std::vector<std::string> output_names;
    std::vector<ColumnTypeInfo> column_types;
    std::vector<ProjectionIndex> projected_columns;
    std::vector<std::vector<Expression*>> rows;

    PhysicalValuesScan(TableIndex table_index,
                       std::vector<std::string> output_names,
                       std::vector<ColumnTypeInfo> column_types,
                       std::vector<ProjectionIndex> projected_columns,
                       std::vector<std::vector<Expression*>> rows,
                       size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::VALUES_SCAN, estimated_cardinality),
          table_index(table_index),
          output_names(std::move(output_names)),
          column_types(std::move(column_types)),
          projected_columns(std::move(projected_columns)),
          rows(std::move(rows)) {}
};

class PhysicalProjection : public PhysicalOperator {
public:
    TableIndex table_index;
    std::vector<Expression*> select_list;
    std::vector<std::string> output_names;
    bool preserve_throwing_expressions = false;
    bool is_onetime_gate = false;
    std::set<size_t> pinned_expression_indices;

    PhysicalProjection(TableIndex table_index,
                       std::vector<Expression*> select_list,
                       std::vector<std::string> output_names,
                       size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::PROJECTION, estimated_cardinality),
          table_index(table_index),
          select_list(std::move(select_list)), output_names(std::move(output_names)) {}
};

class PhysicalFilter : public PhysicalOperator {
public:
    std::vector<Expression*> expressions;

    PhysicalFilter(std::vector<Expression*> expressions, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::FILTER, estimated_cardinality),
          expressions(std::move(expressions)) {}
};

class PhysicalDistinct : public PhysicalOperator {
public:
    std::vector<Expression*> expressions;

    PhysicalDistinct(std::vector<Expression*> expressions, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::DISTINCT, estimated_cardinality),
          expressions(std::move(expressions)) {}
};

class PhysicalSetOperation : public PhysicalOperator {
public:
    TableIndex table_index;
    SetOperationType setop_type;
    bool all = false;
    std::vector<std::string> output_names;

    PhysicalSetOperation(TableIndex table_index,
                         SetOperationType setop_type,
                         bool all,
                         std::vector<std::string> output_names,
                         size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::SET_OPERATION, estimated_cardinality),
          table_index(table_index),
          setop_type(setop_type),
          all(all),
          output_names(std::move(output_names)) {}
};

class PhysicalLimit : public PhysicalOperator {
public:
    Expression* limit_count;
    Expression* limit_offset;
    /* `FETCH FIRST n ROWS WITH TIES`: peers of the n-th ordered row are returned too. */
    bool with_ties = false;

    PhysicalLimit(Expression* limit_count, Expression* limit_offset, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::LIMIT, estimated_cardinality),
          limit_count(limit_count), limit_offset(limit_offset) {}
};

class PhysicalExpandRows : public PhysicalOperator {
public:
    Expression* repeat_count;

    PhysicalExpandRows(Expression* repeat_count, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::EXPAND_ROWS, estimated_cardinality),
          repeat_count(repeat_count) {}
};

struct PhysicalPreProjection {
    ColumnBinding binding{};
    Expression* expr = nullptr;
    core::LogicalType logical_type = core::LogicalType::Invalid();
};

struct PhysicalWindowExpr {
    std::string function_name;
    WindowFunctionKind kind = WindowFunctionKind::UNKNOWN;
    core::LogicalType return_type = core::LogicalType::Invalid();
    std::string output_name;
    std::vector<Expression*> args;
    Expression* filter_expr = nullptr;
    WindowFrameMode frame_mode = WindowFrameMode::RANGE;
    WindowFrameBound frame_start = WindowFrameBound::UNBOUNDED_PRECEDING;
    WindowFrameBound frame_end = WindowFrameBound::CURRENT_ROW;
    WindowFrameExclude frame_exclude = WindowFrameExclude::NO_OTHERS;
    int64_t start_offset = 0;
    int64_t end_offset = 0;
    WindowRangeOffset start_range_offset{};
    WindowRangeOffset end_range_offset{};
};

class PhysicalWindow : public PhysicalOperator {
public:
    TableIndex table_index;
    std::vector<std::string> function_names;
    std::vector<std::string> output_names;
    std::vector<PhysicalWindowExpr> window_exprs;
    std::vector<Expression*> partitions;
    std::vector<Expression*> orders;
    std::vector<bool> order_ascending;
    std::vector<bool> order_nulls_first;
    std::vector<PhysicalPreProjection> pre_projections;
    uint64_t rank_limit = 0;
    std::vector<ColumnBinding> required_child_bindings;
    bool has_required_child_bindings = false;

    PhysicalWindow(TableIndex table_index,
                   std::vector<std::string> function_names,
                   std::vector<std::string> output_names,
                   std::vector<PhysicalWindowExpr> window_exprs,
                   std::vector<Expression*> partitions,
                   std::vector<Expression*> orders,
                   std::vector<bool> order_ascending,
                   std::vector<bool> order_nulls_first,
                   size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::WINDOW, estimated_cardinality),
          table_index(table_index),
          function_names(std::move(function_names)),
          output_names(std::move(output_names)),
          window_exprs(std::move(window_exprs)),
          partitions(std::move(partitions)),
          orders(std::move(orders)),
          order_ascending(std::move(order_ascending)),
          order_nulls_first(std::move(order_nulls_first)) {}
};

class PhysicalCrossProduct : public PhysicalOperator {
public:
    explicit PhysicalCrossProduct(size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::CROSS_PRODUCT, estimated_cardinality) {}
};

class PhysicalHashJoin : public PhysicalOperator {
public:
    using JoinKeyProjection = PhysicalPreProjection;

    int join_type;
    bool dependent = false;
    bool delim_join = false;
    bool build_left = false;
    bool build_output = false;
    TableIndex mark_index{static_cast<size_t>(-1)};
    bool has_mark_index = false;
    bool invert_result = false;
    bool null_keys_match = false;
    bool null_aware_mark = false;
    std::vector<ColumnBinding> correlated_columns;
    std::vector<Expression*> conditions;
    std::vector<JoinKeyProjection> left_key_projections;
    std::vector<JoinKeyProjection> right_key_projections;

    PhysicalHashJoin(int join_type, std::vector<Expression*> conditions, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::HASH_JOIN, estimated_cardinality),
          join_type(join_type), conditions(std::move(conditions)) {}
};

class PhysicalDelimScan : public PhysicalOperator {
public:
    TableIndex table_index;
    std::vector<ColumnBinding> correlated_columns;
    const PhysicalOperator* delim_outer_child = nullptr;
    std::vector<ColumnBinding> delim_outer_bindings;
    std::vector<std::string> output_names;

    PhysicalDelimScan(TableIndex table_index, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::DELIM_SCAN, estimated_cardinality), table_index(table_index) {}
};

class PhysicalMaterializedCTE : public PhysicalOperator {
public:
    TableIndex table_index;
    std::string cte_name;
    std::vector<ColumnBinding> output_bindings;

    PhysicalMaterializedCTE(TableIndex table_index, std::string cte_name,
                            std::vector<ColumnBinding> output_bindings,
                            size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::MATERIALIZED_CTE, estimated_cardinality),
          table_index(table_index),
          cte_name(std::move(cte_name)),
          output_bindings(std::move(output_bindings)) {}
};

class PhysicalRecursiveCTE : public PhysicalOperator {
public:
    TableIndex table_index;
    TableIndex working_table_index;
    std::string cte_name;
    bool union_all = true;
    std::vector<ColumnBinding> output_bindings;
    std::vector<ColumnBinding> recursive_output_bindings;
    std::vector<std::string> output_names;
    std::vector<core::LogicalType> output_types;

    PhysicalRecursiveCTE(TableIndex table_index,
                         TableIndex working_table_index,
                         std::string cte_name,
                         bool union_all,
                         std::vector<ColumnBinding> output_bindings,
                         std::vector<ColumnBinding> recursive_output_bindings,
                         std::vector<std::string> output_names,
                         std::vector<core::LogicalType> output_types,
                         size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::RECURSIVE_CTE, estimated_cardinality),
          table_index(table_index),
          working_table_index(working_table_index),
          cte_name(std::move(cte_name)),
          union_all(union_all),
          output_bindings(std::move(output_bindings)),
          recursive_output_bindings(std::move(recursive_output_bindings)),
          output_names(std::move(output_names)),
          output_types(std::move(output_types)) {}
};

class PhysicalCTEScan : public PhysicalOperator {
public:
    TableIndex table_index;
    TableIndex cte_index;
    std::string cte_name;
    std::vector<std::string> output_names;

    PhysicalCTEScan(TableIndex table_index, TableIndex cte_index, std::string cte_name,
                    size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::CTE_SCAN, estimated_cardinality),
          table_index(table_index),
          cte_index(cte_index),
          cte_name(std::move(cte_name)) {}
};

class PhysicalHashAggregate : public PhysicalOperator {
public:
    TableIndex group_index;
    TableIndex aggregate_index;
    std::vector<Expression*> groups;
    std::vector<Expression*> expressions;
    std::vector<std::string> group_names;
    std::vector<std::string> aggregate_names;
    std::vector<PhysicalPreProjection> pre_projections;

    PhysicalHashAggregate(TableIndex group_index, TableIndex aggregate_index,
                          std::vector<Expression*> groups, std::vector<Expression*> expressions,
                          std::vector<std::string> group_names, std::vector<std::string> aggregate_names,
                          size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::HASH_GROUP_BY, estimated_cardinality),
          group_index(group_index), aggregate_index(aggregate_index),
          groups(std::move(groups)), expressions(std::move(expressions)),
          group_names(std::move(group_names)), aggregate_names(std::move(aggregate_names)) {}
};

class PhysicalOrderBy : public PhysicalOperator {
public:
    std::vector<Expression*> orders;
    std::vector<bool> ascending;
    std::vector<bool> nulls_first;

    PhysicalOrderBy(std::vector<Expression*> orders,
                    size_t estimated_cardinality,
                    std::vector<bool> ascending = {},
                    std::vector<bool> nulls_first = {})
        : PhysicalOperator(PhysicalOperatorType::ORDER_BY, estimated_cardinality),
          orders(std::move(orders)),
          ascending(std::move(ascending)),
          nulls_first(std::move(nulls_first)) {}
};

} // namespace yaap
