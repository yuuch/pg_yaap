#include "optimizer/physical/physical_plan_printer.hpp"

#include <string>
#include <vector>

namespace yaap {

namespace {

const char *FormatJoinOpName(const PhysicalHashJoin &join) noexcept {
    if (join.delim_join) {
        if (join.exec_mode == PhysicalHashJoinExecMode::BUILD_SEMI)
            return "RIGHT_DELIM_HASH_JOIN";
        return "LEFT_DELIM_HASH_JOIN";
    }
    return "HASH_JOIN";
}

const char *FormatJoinTypeName(const PhysicalHashJoin &join) noexcept {
    if (join.exec_mode == PhysicalHashJoinExecMode::BUILD_SEMI)
        return "RIGHT_SEMI";
    switch (join.join_type) {
        case JoinType::INNER:  return "INNER";
        case JoinType::LEFT:   return "LEFT";
        case JoinType::FULL:   return "FULL";
        case JoinType::RIGHT:  return "RIGHT";
        case JoinType::SEMI:   return "SEMI";
        case JoinType::ANTI:   return "ANTI";
        case JoinType::MARK:   return "MARK";
        case JoinType::SINGLE: return "SINGLE";
    }
    return "UNKNOWN";
}

const char *FormatSetOperationName(SetOperationType setop_type) noexcept {
    switch (setop_type) {
        case SetOperationType::UNION:
            return "UNION";
        case SetOperationType::INTERSECT:
            return "INTERSECT";
        case SetOperationType::EXCEPT:
            return "EXCEPT";
    }
    return "UNKNOWN";
}

void AppendDetailList(std::string &out, const std::vector<std::string> &details) {
    if (details.empty())
        return;
    out += " [";
    for (size_t i = 0; i < details.size(); ++i) {
        if (i != 0)
            out += ", ";
        out += details[i];
    }
    out += "]";
}

std::vector<std::string> BuildOperatorDetails(const PhysicalOperator &op) {
    std::vector<std::string> details;
    details.push_back("rows=" + std::to_string(op.estimated_cardinality));
    details.push_back("cols=" + std::to_string(op.outputs.size()));

    switch (op.type) {
        case PhysicalOperatorType::TABLE_SCAN: {
            const auto &scan = static_cast<const PhysicalTableScan &>(op);
            details.push_back("table=" + scan.table_name);
            if (scan.access_path.method == TableAccessMethod::INDEX_SCAN ||
                scan.access_path.method == TableAccessMethod::INDEX_ONLY_SCAN) {
                if (!scan.access_path.index_name.empty())
                    details.push_back("index=" + scan.access_path.index_name);
                if (scan.access_path.direction == IndexScanDirection::BACKWARD)
                    details.push_back("dir=BWD");
                if (scan.access_path.preserves_order)
                    details.push_back("ordered=true");
                if (!scan.access_path.index_keys.empty())
                    details.push_back("keys=" + std::to_string(scan.access_path.index_keys.size()));
                if (!scan.access_path.residual_filters.empty())
                    details.push_back("residual=" + std::to_string(scan.access_path.residual_filters.size()));
            } else if (scan.access_path.method == TableAccessMethod::BITMAP_HEAP_SCAN) {
                if (!scan.access_path.index_name.empty())
                    details.push_back("index=" + scan.access_path.index_name);
                if (scan.access_path.bitmap_nodes.size() > 1)
                    details.push_back("bitmap_nodes=" + std::to_string(scan.access_path.bitmap_nodes.size()));
                if (!scan.access_path.residual_filters.empty())
                    details.push_back("residual=" + std::to_string(scan.access_path.residual_filters.size()));
            }
            if (scan.tablesample.method != TableSampleMethod::NONE) {
                const char *m = (scan.tablesample.method == TableSampleMethod::SYSTEM)
                    ? "SYSTEM" : "BERNOULLI";
                details.push_back(std::string("sample=") + m);
            }
            if (scan.is_partitioned)
                details.push_back("parts=" + std::to_string(scan.partitions.size()));
            if (!scan.filters.empty())
                details.push_back("filters=" + std::to_string(scan.filters.size()));
            if (!scan.runtime_filters.empty())
                details.push_back("rf=" + std::to_string(scan.runtime_filters.size()));
            if (scan.has_topn_dynamic_filter)
                details.push_back("topn_filter=true");
            if (scan.emit_rowref)
                details.push_back("emit_rowref=true");
            break;
        }
        case PhysicalOperatorType::HEAP_FETCH: {
            const auto &hf = static_cast<const PhysicalHeapFetch &>(op);
            details.push_back("table=" + hf.table_name);
            details.push_back("fetch_cols=" + std::to_string(hf.fetch_columns.size()));
            if (hf.is_partitioned)
                details.push_back("parts=" + std::to_string(hf.partitions.size()));
            break;
        }
        case PhysicalOperatorType::DUMMY_SCAN:
            break;
        case PhysicalOperatorType::VALUES_SCAN: {
            const auto &scan = static_cast<const PhysicalValuesScan &>(op);
            details.push_back("tuple_rows=" + std::to_string(scan.rows.size()));
            break;
        }
        case PhysicalOperatorType::PROJECTION: {
            const auto &projection = static_cast<const PhysicalProjection &>(op);
            details.push_back("exprs=" + std::to_string(projection.select_list.size()));
            break;
        }
        case PhysicalOperatorType::FILTER: {
            const auto &filter = static_cast<const PhysicalFilter &>(op);
            details.push_back("preds=" + std::to_string(filter.expressions.size()));
            break;
        }
        case PhysicalOperatorType::DISTINCT: {
            const auto &distinct = static_cast<const PhysicalDistinct &>(op);
            details.push_back("keys=" + std::to_string(distinct.expressions.size()));
            break;
        }
        case PhysicalOperatorType::SET_OPERATION: {
            const auto &setop = static_cast<const PhysicalSetOperation &>(op);
            details.push_back(std::string("op=") + FormatSetOperationName(setop.setop_type));
            details.push_back(setop.all ? "all=true" : "all=false");
            break;
        }
        case PhysicalOperatorType::LIMIT: {
            const auto &limit = static_cast<const PhysicalLimit &>(op);
            if (limit.limit_count == nullptr)
                details.push_back("limit=ALL");
            if (limit.limit_offset != nullptr)
                details.push_back("has_offset=true");
            if (limit.with_ties)
                details.push_back("with_ties");
            break;
        }
        case PhysicalOperatorType::TOP_N: {
            const auto &topn = static_cast<const PhysicalTopN &>(op);
            details.push_back("limit=" + std::to_string(topn.limit_count));
            if (topn.limit_offset > 0)
                details.push_back("offset=" + std::to_string(topn.limit_offset));
            details.push_back("keys=" + std::to_string(topn.orders.size()));
            if (!topn.pre_projections.empty())
                details.push_back("pre_proj=" + std::to_string(topn.pre_projections.size()));
            if (topn.dynamic_filter.kind == PhysicalTopNDynamicFilterKind::SCAN_BOUND)
                details.push_back("dyn_filter=scan");
            else if (topn.dynamic_filter.kind == PhysicalTopNDynamicFilterKind::HASH_AGG_PREFIX)
                details.push_back(topn.dynamic_filter.has_scan_pushdown
                    ? "dyn_filter=agg+scan"
                    : "dyn_filter=agg");
            if (topn.with_ties)
                details.push_back("with_ties");
            break;
        }
        case PhysicalOperatorType::EXPAND_ROWS:
            break;
        case PhysicalOperatorType::WINDOW: {
            const auto &window = static_cast<const PhysicalWindow &>(op);
            details.push_back("funcs=" + std::to_string(window.function_names.size()));
            details.push_back(window.exec_mode == PhysicalWindowExecMode::STREAMING
                ? "mode=streaming" : "mode=partitioned");
            if (!window.partitions.empty())
                details.push_back("partitions=" + std::to_string(window.partitions.size()));
            if (!window.orders.empty())
                details.push_back("orders=" + std::to_string(window.orders.size()));
            if (!window.pre_projections.empty())
                details.push_back("pre_proj=" + std::to_string(window.pre_projections.size()));
            if (window.rank_limit > 0)
                details.push_back("rank_limit=" + std::to_string(window.rank_limit));
            break;
        }
        case PhysicalOperatorType::HASH_JOIN: {
            const auto &join = static_cast<const PhysicalHashJoin &>(op);
            details.push_back(std::string("type=") + FormatJoinTypeName(join));
            details.push_back(join.BuildLeft() ? "build=left" : "build=right");
            if (join.join_type == JoinType::SEMI || join.join_type == JoinType::ANTI)
                details.push_back(join.BuildOutput() ? "output=build" : "output=probe");
            if (join.exec_mode == PhysicalHashJoinExecMode::MARK_FILTER_NOT)
                details.push_back("mode=filter_not");
            if (!join.conditions.empty())
                details.push_back("conds=" + std::to_string(join.conditions.size()));
            if (!join.left_key_projections.empty() || !join.right_key_projections.empty()) {
                details.push_back("key_proj=" +
                    std::to_string(join.left_key_projections.size()) + "/" +
                    std::to_string(join.right_key_projections.size()));
            }
            if (!join.runtime_filters.empty())
                details.push_back("rf=" + std::to_string(join.runtime_filters.size()));
            if (join.dependent)
                details.push_back("dependent=true");
            if (join.delim_join && !join.correlated_columns.empty())
                details.push_back("corr=" + std::to_string(join.correlated_columns.size()));
            break;
        }
        case PhysicalOperatorType::RANGE_JOIN: {
            const auto &rj = static_cast<const PhysicalRangeJoin &>(op);
            details.push_back(rj.range_preds.size() >= 2 ? "algo=IEJoin" : "algo=PMJ");
            details.push_back(rj.build_left ? "build=left" : "build=right");
            details.push_back("preds=" + std::to_string(rj.range_preds.size()));
            if (!rj.residual_filters.empty())
                details.push_back("residual=" + std::to_string(rj.residual_filters.size()));
            break;
        }
        case PhysicalOperatorType::DELIM_SCAN: {
            const auto &delim_scan = static_cast<const PhysicalDelimScan &>(op);
            if (!delim_scan.correlated_columns.empty())
                details.push_back("corr=" + std::to_string(delim_scan.correlated_columns.size()));
            break;
        }
        case PhysicalOperatorType::MATERIALIZED_CTE: {
            const auto &cte = static_cast<const PhysicalMaterializedCTE &>(op);
            details.push_back("cte=" + cte.cte_name);
            break;
        }
        case PhysicalOperatorType::RECURSIVE_CTE: {
            const auto &rec = static_cast<const PhysicalRecursiveCTE &>(op);
            details.push_back("cte=" + rec.cte_name);
            details.push_back(std::string("union=") + (rec.union_all ? "ALL" : "DISTINCT"));
            break;
        }
        case PhysicalOperatorType::CTE_SCAN: {
            const auto &scan = static_cast<const PhysicalCTEScan &>(op);
            details.push_back("cte=" + scan.cte_name);
            break;
        }
        case PhysicalOperatorType::CROSS_PRODUCT: {
            const auto &cp = static_cast<const PhysicalCrossProduct &>(op);
            details.push_back(cp.build_left ? "build=left" : "build=right");
            break;
        }
        case PhysicalOperatorType::HASH_GROUP_BY: {
            const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
            if (!agg.groups.empty()) {
                details.push_back("groups=" + std::to_string(agg.groups.size()));
                if (agg.exec_strategy == PhysicalHashAggStrategy::PERFECT_HASH)
                    details.push_back("strategy=perfect_hash");
            }
            if (!agg.expressions.empty())
                details.push_back("aggs=" + std::to_string(agg.expressions.size()));
            if (!agg.pre_projections.empty())
                details.push_back("pre_proj=" + std::to_string(agg.pre_projections.size()));
            if (agg.has_topn_prefix_pruning)
                details.push_back("topn_prune=true");
            break;
        }
        case PhysicalOperatorType::ORDER_BY: {
            const auto &order = static_cast<const PhysicalOrderBy &>(op);
            details.push_back("keys=" + std::to_string(order.orders.size()));
            if (order.HasLimitClause())
                details.push_back("bounded=true");
            if (order.WithTies())
                details.push_back("with_ties");
            break;
        }
    }
    return details;
}

void AppendNodeTree(const PhysicalOperator &op,
                    const std::string &prefix,
                    bool is_last,
                    bool is_root,
                    std::string &out) {
    out += prefix;
    if (!is_root)
        out += is_last ? "`- " : "|- ";
    out += FormatPhysicalOperatorName(op);
    AppendDetailList(out, BuildOperatorDetails(op));
    out += "\n";

    const std::string child_prefix = prefix + (is_root ? "" : (is_last ? "   " : "|  "));
    for (size_t i = 0; i < op.children.size(); ++i) {
        const bool child_is_last = (i + 1 == op.children.size());
        if (op.children[i] == nullptr) {
            out += child_prefix;
            out += child_is_last ? "`- NULL\n" : "|- NULL\n";
            continue;
        }
        AppendNodeTree(*op.children[i], child_prefix, child_is_last, false, out);
    }
}

} // namespace

const char *FormatPhysicalOperatorName(const PhysicalOperator &op) noexcept {
    switch (op.type) {
        case PhysicalOperatorType::TABLE_SCAN: {
            const auto &scan = static_cast<const PhysicalTableScan &>(op);
            switch (scan.access_path.method) {
                case TableAccessMethod::BITMAP_HEAP_SCAN: return "BITMAP_HEAP_SCAN";
                case TableAccessMethod::INDEX_SCAN:       return "INDEX_SCAN";
                case TableAccessMethod::INDEX_ONLY_SCAN:  return "INDEX_ONLY_SCAN";
                case TableAccessMethod::SEQ_SCAN:         return "TABLE_SCAN";
            }
            return "TABLE_SCAN";
        }
        case PhysicalOperatorType::HEAP_FETCH: return "HEAP_FETCH";
        case PhysicalOperatorType::DUMMY_SCAN: return "DUMMY_SCAN";
        case PhysicalOperatorType::VALUES_SCAN: return "VALUES_SCAN";
        case PhysicalOperatorType::PROJECTION: return "PROJECTION";
        case PhysicalOperatorType::FILTER: return "FILTER";
        case PhysicalOperatorType::DISTINCT: return "DISTINCT";
        case PhysicalOperatorType::SET_OPERATION: return "SET_OPERATION";
        case PhysicalOperatorType::LIMIT: return "LIMIT";
        case PhysicalOperatorType::TOP_N: return "TOP_N";
        case PhysicalOperatorType::EXPAND_ROWS: return "EXPAND_ROWS";
        case PhysicalOperatorType::WINDOW: {
            const auto &win = static_cast<const PhysicalWindow &>(op);
            return win.exec_mode == PhysicalWindowExecMode::STREAMING
                ? "STREAMING_WINDOW"
                : "WINDOW";
        }
        case PhysicalOperatorType::HASH_JOIN:
            return FormatJoinOpName(static_cast<const PhysicalHashJoin &>(op));
        case PhysicalOperatorType::RANGE_JOIN: {
            const auto &rj = static_cast<const PhysicalRangeJoin &>(op);
            return rj.delim_join ? "LEFT_DELIM_RANGE_JOIN" : "RANGE_JOIN";
        }
        case PhysicalOperatorType::DELIM_SCAN: return "DELIM_SCAN";
        case PhysicalOperatorType::MATERIALIZED_CTE: return "MATERIALIZED_CTE";
        case PhysicalOperatorType::RECURSIVE_CTE: return "RECURSIVE_CTE";
        case PhysicalOperatorType::CTE_SCAN: return "CTE_SCAN";
        case PhysicalOperatorType::CROSS_PRODUCT: return "CROSS_PRODUCT";
        case PhysicalOperatorType::HASH_GROUP_BY: {
            const auto &agg = static_cast<const PhysicalHashAggregate &>(op);
            if (agg.groups.empty())
                return "UNGROUPED_AGGREGATE";
            return agg.exec_strategy == PhysicalHashAggStrategy::PERFECT_HASH
                ? "PERFECT_HASH_GROUP_BY"
                : "HASH_GROUP_BY";
        }
        case PhysicalOperatorType::ORDER_BY: return "ORDER_BY";
    }
    return "UNKNOWN";
}

std::string FormatPhysicalPlanTree(const PhysicalOperator &root) {
    std::string out;
    AppendNodeTree(root, "", true, true, out);
    return out;
}

} // namespace yaap
