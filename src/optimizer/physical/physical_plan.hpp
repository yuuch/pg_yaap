#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "optimizer/access_path.hpp"
#include "optimizer/logical_operator.hpp"
#include "types/external_type.hpp"

namespace yaap {

enum class PhysicalOperatorType {
    TABLE_SCAN,
    HEAP_FETCH,
    DUMMY_SCAN,
    VALUES_SCAN,
    PROJECTION,
    FILTER,
    DISTINCT,
    SET_OPERATION,
    LIMIT,
    TOP_N,
    EXPAND_ROWS,
    WINDOW,
    HASH_JOIN,
    RANGE_JOIN,
    DELIM_SCAN,
    MATERIALIZED_CTE,
    RECURSIVE_CTE,
    CTE_SCAN,
    CROSS_PRODUCT,
    HASH_GROUP_BY,
    ORDER_BY
};

enum class PhysicalWindowExecMode : uint8_t {
    PARTITIONED = 0,
    STREAMING   = 1,
};

enum class PhysicalHashAggStrategy : uint8_t {
    RADIX_HASH   = 0,
    PERFECT_HASH = 1,
};

enum class PhysicalRangeCmpOp : uint8_t {
    LT = 0,
    LE = 1,
    GT = 2,
    GE = 3,
};

enum class PhysicalOrderLimitMode : uint8_t {
    NONE      = 0,
    EXACT     = 1,
    WITH_TIES = 2,
};

enum class PhysicalJoinBuildSide : uint8_t {
    BUILD_RIGHT = 0,
    BUILD_LEFT  = 1,
};

enum class PhysicalHashJoinExecMode : uint8_t {
    INNER           = 0,
    LEFT            = 1,
    RIGHT           = 2,
    FULL            = 3,
    SEMI            = 4,
    ANTI            = 5,
    BUILD_SEMI      = 6,
    BUILD_ANTI      = 7,
    MARK            = 8,
    MARK_FILTER_NOT = 9,
    SINGLE          = 10,
};

struct PhysicalJoinRuntimeFilter {
    uint16_t plan_filter_id = 0;
    ColumnBinding probe_key_binding{};
    ColumnBinding build_key_binding{};
    TableIndex target_scan_table_index{};
    uint16_t target_scan_col_idx = 0;
    bool has_target_scan = false;
    core::PhysicalType storage_phys = core::PhysicalType::INVALID;
    uint64_t estimated_build_rows = 0;
};

struct PhysicalScanRuntimeFilter {
    uint16_t plan_filter_id = 0;
    uint16_t column_idx = 0;
    core::PhysicalType storage_phys = core::PhysicalType::INVALID;
};

enum class PhysicalTopNDynamicFilterKind : uint8_t {
    NONE            = 0,
    SCAN_BOUND      = 1,
    HASH_AGG_PREFIX = 2,
};

struct PhysicalTopNDynamicFilterSpec {
    PhysicalTopNDynamicFilterKind kind = PhysicalTopNDynamicFilterKind::NONE;
    TableIndex target_scan_table_index{};
    uint16_t target_scan_col_idx = 0;
    uint16_t target_group_col_idx = 0;
    core::PhysicalType lead_bank = core::PhysicalType::INVALID;
    bool has_scan_pushdown = false;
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
    unsigned int relid;
    std::string table_name;
    std::vector<std::string> column_names;
    std::vector<ColumnTypeInfo> column_types;
    std::vector<ProjectionIndex> projected_columns;
    std::vector<Expression*> filters;
    bool is_partitioned = false;
    std::vector<PartitionLeafSpec> partitions;
    TableSampleSpec tablesample;
    TableAccessPath access_path;
    bool emit_rowref = false;
    ColumnBinding rowref_binding{};
    std::vector<PhysicalScanRuntimeFilter> runtime_filters;
    bool has_topn_dynamic_filter = false;

    PhysicalTableScan(TableIndex table_index, unsigned int relid, std::string table_name,
                      std::vector<ColumnTypeInfo> column_types,
                      std::vector<ProjectionIndex> projected_columns,
                      std::vector<Expression*> filters, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::TABLE_SCAN, estimated_cardinality),
          table_index(table_index), relid(relid), table_name(std::move(table_name)),
          column_types(std::move(column_types)), projected_columns(std::move(projected_columns)),
          filters(std::move(filters)) {}
};

class PhysicalHeapFetch : public PhysicalOperator {
public:
    TableIndex table_index;
    unsigned int relid;
    std::string table_name;
    ColumnBinding rowref_binding;
    std::vector<ColumnTypeInfo> column_types;
    std::vector<ProjectionIndex> fetch_columns;
    bool is_partitioned = false;
    std::vector<PartitionLeafSpec> partitions;

    PhysicalHeapFetch(TableIndex table_index,
                      unsigned int relid,
                      std::string table_name,
                      ColumnBinding rowref_binding,
                      std::vector<ColumnTypeInfo> column_types,
                      std::vector<ProjectionIndex> fetch_columns,
                      size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::HEAP_FETCH, estimated_cardinality),
          table_index(table_index),
          relid(relid),
          table_name(std::move(table_name)),
          rowref_binding(rowref_binding),
          column_types(std::move(column_types)),
          fetch_columns(std::move(fetch_columns)) {}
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

struct PhysicalPreProjection {
    ColumnBinding binding{};
    Expression* expr = nullptr;
    core::LogicalType logical_type = core::LogicalType::Invalid();
};

class PhysicalTopN : public PhysicalOperator {
public:
    uint64_t limit_count = 0;
    uint64_t limit_offset = 0;
    bool with_ties = false;
    std::vector<Expression*> orders;
    std::vector<bool> ascending;
    std::vector<bool> nulls_first;
    std::vector<PhysicalPreProjection> pre_projections;
    PhysicalTopNDynamicFilterSpec dynamic_filter{};

    PhysicalTopN(uint64_t limit_count,
                 uint64_t limit_offset,
                 bool with_ties,
                 std::vector<Expression*> orders,
                 std::vector<bool> ascending,
                 std::vector<bool> nulls_first,
                 size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::TOP_N, estimated_cardinality),
          limit_count(limit_count),
          limit_offset(limit_offset),
          with_ties(with_ties),
          orders(std::move(orders)),
          ascending(std::move(ascending)),
          nulls_first(std::move(nulls_first)) {}
};

class PhysicalExpandRows : public PhysicalOperator {
public:
    Expression* repeat_count;

    PhysicalExpandRows(Expression* repeat_count, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::EXPAND_ROWS, estimated_cardinality),
          repeat_count(repeat_count) {}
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
    PhysicalWindowExecMode exec_mode = PhysicalWindowExecMode::PARTITIONED;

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
    bool build_left = false;

    explicit PhysicalCrossProduct(size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::CROSS_PRODUCT, estimated_cardinality) {}
};

class PhysicalHashJoin : public PhysicalOperator {
public:
    using JoinKeyProjection = PhysicalPreProjection;

    JoinType join_type;
    PhysicalJoinBuildSide build_side = PhysicalJoinBuildSide::BUILD_RIGHT;
    PhysicalHashJoinExecMode exec_mode = PhysicalHashJoinExecMode::INNER;
    bool dependent = false;
    bool delim_join = false;
    std::optional<TableIndex> delim_index;
    std::optional<TableIndex> mark_index;
    bool mark_inverted = false;
    bool null_keys_match = false;
    bool null_aware_mark = false;
    std::vector<ColumnBinding> correlated_columns;
    std::vector<Expression*> conditions;
    std::vector<JoinKeyProjection> left_key_projections;
    std::vector<JoinKeyProjection> right_key_projections;
    std::vector<PhysicalJoinRuntimeFilter> runtime_filters;

    bool BuildLeft() const noexcept {
        return build_side == PhysicalJoinBuildSide::BUILD_LEFT;
    }

    bool BuildOutput() const noexcept {
        return exec_mode == PhysicalHashJoinExecMode::BUILD_SEMI ||
               exec_mode == PhysicalHashJoinExecMode::BUILD_ANTI;
    }

    PhysicalHashJoin(JoinType join_type, std::vector<Expression*> conditions, size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::HASH_JOIN, estimated_cardinality),
          join_type(join_type), conditions(std::move(conditions)) {}
};

struct PhysicalRangeJoinPred {
    Expression* probe_expr = nullptr;
    Expression* build_expr = nullptr;
    PhysicalRangeCmpOp cmp_op = PhysicalRangeCmpOp::LT;
    uint32_t collation_tag = 0;
};

class PhysicalRangeJoin : public PhysicalOperator {
public:
    bool build_left = false;
    bool delim_join = false;
    std::optional<TableIndex> delim_index;
    std::vector<ColumnBinding> correlated_columns;
    std::vector<PhysicalRangeJoinPred> range_preds;
    std::vector<Expression*> residual_filters;

    PhysicalRangeJoin(bool build_left,
                      std::vector<PhysicalRangeJoinPred> range_preds,
                      std::vector<Expression*> residual_filters,
                      size_t estimated_cardinality)
        : PhysicalOperator(PhysicalOperatorType::RANGE_JOIN, estimated_cardinality),
          build_left(build_left),
          range_preds(std::move(range_preds)),
          residual_filters(std::move(residual_filters)) {}
};

class PhysicalDelimScan : public PhysicalOperator {
public:
    TableIndex table_index;
    std::vector<ColumnBinding> correlated_columns;
    std::optional<TableIndex> delim_index;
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
    PhysicalHashAggStrategy exec_strategy = PhysicalHashAggStrategy::RADIX_HASH;
    uint32_t perfect_hash_capacity = 0;
    bool has_topn_prefix_pruning = false;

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
    PhysicalOrderLimitMode limit_mode = PhysicalOrderLimitMode::NONE;
    Expression* limit_count = nullptr;
    Expression* limit_offset = nullptr;

    bool HasLimitClause() const noexcept {
        return limit_mode != PhysicalOrderLimitMode::NONE;
    }

    bool WithTies() const noexcept {
        return limit_mode == PhysicalOrderLimitMode::WITH_TIES;
    }

    PhysicalOrderBy(std::vector<Expression*> orders,
                    size_t estimated_cardinality,
                    std::vector<bool> ascending = {},
                    std::vector<bool> nulls_first = {})
        : PhysicalOperator(PhysicalOperatorType::ORDER_BY, estimated_cardinality),
          orders(std::move(orders)),
          ascending(std::move(ascending)),
          nulls_first(std::move(nulls_first)) {}
};

struct PhysicalPlan {
    std::unique_ptr<PhysicalOperator> root;
    core::TypeRegistry type_registry;

    PhysicalPlan() = default;
    explicit PhysicalPlan(std::unique_ptr<PhysicalOperator> root_in,
                          core::TypeRegistry type_registry_in = {})
        : root(std::move(root_in)),
          type_registry(std::move(type_registry_in)) {}

    PhysicalPlan(PhysicalPlan &&) = default;
    PhysicalPlan &operator=(PhysicalPlan &&) = default;
    PhysicalPlan(const PhysicalPlan &) = delete;
    PhysicalPlan &operator=(const PhysicalPlan &) = delete;

    bool Empty() const noexcept { return root == nullptr; }
    explicit operator bool() const noexcept { return root != nullptr; }
};

} // namespace yaap
