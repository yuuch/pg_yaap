#include "optimizer/planner/decorrelation/decorrelate_dependent_join.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/planner/decorrelation/decorrelate_internal.hpp"
#include "optimizer/planner/decorrelation/decorrelate_rewrite_utils.hpp"
#include "optimizer/rewrite/expression_rewriter.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <map>

namespace yaap {


using namespace decorrelate_detail;

namespace {

bool CanPushDownDelimGet(const LogicalOperator* node,
                         bool allow_ungrouped_agg_at_top,
                         const std::set<size_t>& outer_tables) {
    if (!node) {
        return false;
    }
    switch (node->type) {
        case LogicalOperatorType::LOGICAL_DUMMY:
        case LogicalOperatorType::LOGICAL_GET:
        case LogicalOperatorType::LOGICAL_DELIM_GET:
        case LogicalOperatorType::LOGICAL_CTE_REF:
            return true;
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto* vals = static_cast<const LogicalValues*>(node);
            for (const auto& row : vals->rows) {
                for (const auto& e : row) {
                    if (ExpressionReferencesAnyAllowedTable(e.get(), outer_tables)) {
                        return false;
                    }
                }
            }
            return true;
        }
        case LogicalOperatorType::LOGICAL_FILTER:
        case LogicalOperatorType::LOGICAL_ORDER:
        case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        case LogicalOperatorType::LOGICAL_PROJECTION:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), allow_ungrouped_agg_at_top, outer_tables);
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
            const auto* agg = static_cast<const LogicalAggregate*>(node);
            if (agg->children.size() != 1) {
                return false;
            }
            if (agg->groups.empty() && !allow_ungrouped_agg_at_top) {
                return false;
            }
            return CanPushDownDelimGet(agg->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_DISTINCT: {
            const auto* distinct = static_cast<const LogicalDistinct*>(node);
            return !distinct->expressions.empty() &&
                   node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_WINDOW:
            return node->children.size() == 1 &&
                   CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        case LogicalOperatorType::LOGICAL_LIMIT: {
            const auto* lim = static_cast<const LogicalLimit*>(node);
            Expression* eff_count = nullptr;
            Expression* eff_offset = nullptr;
            if (!ValidateDecorrelatedLimitSpecs(lim, eff_count, eff_offset)) {
                return false;
            }
            const LogicalOperator* base = lim->children[0].get();
            if (base && base->type == LogicalOperatorType::LOGICAL_ORDER) {
                if (base->children.size() != 1) {
                    return false;
                }
                base = base->children[0].get();
            }
            return CanPushDownDelimGet(base, false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
            if (node->children.size() != 2) {
                return false;
            }
            const bool left_corr = SubtreeReferencesAnyTable(node->children[0].get(), outer_tables);
            const bool right_corr = SubtreeReferencesAnyTable(node->children[1].get(), outer_tables);
            if (left_corr && right_corr) {
                return CanPushDownDelimGet(node->children[0].get(), false, outer_tables) &&
                       CanPushDownDelimGet(node->children[1].get(), false, outer_tables);
            }
            if (right_corr) {
                return CanPushDownDelimGet(node->children[1].get(), false, outer_tables);
            }
            return CanPushDownDelimGet(node->children[0].get(), false, outer_tables);
        }
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
            const auto* join = static_cast<const LogicalComparisonJoin*>(node);
            if (join->children.size() != 2) {
                return false;
            }
            if (join->IsDependent()) {
                if (join->join_type == JOIN_RIGHT || join->join_type == JOIN_FULL) {
                    return false;
                }
                return CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
            }
            const bool left_corr = SubtreeReferencesAnyTable(join->children[0].get(), outer_tables);
            const bool right_corr = SubtreeReferencesAnyTable(join->children[1].get(), outer_tables);
            switch (join->join_type) {
                case JOIN_INNER:
                    if (left_corr && right_corr) {
                        return CanPushDownDelimGet(node->children[0].get(), false, outer_tables) &&
                               CanPushDownDelimGet(node->children[1].get(), false, outer_tables);
                    }
                    if (right_corr) {
                        return CanPushDownDelimGet(join->children[1].get(), false, outer_tables);
                    }
                    return CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
                case JOIN_LEFT:
                case JOIN_SEMI:
                case JOIN_ANTI:
                case JOIN_MARK:
                case JOIN_SINGLE:
                    return !right_corr &&
                           CanPushDownDelimGet(join->children[0].get(), false, outer_tables);
                case JOIN_RIGHT:
                    return !left_corr &&
                           CanPushDownDelimGet(join->children[1].get(), false, outer_tables);
                default:
                    return false;
            }
        }
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            const auto* setop = static_cast<const LogicalSetOperation*>(node);
            if (setop->setop_type != SetOperationType::UNION || !setop->all ||
                setop->children.size() != 2) {
                return false;
            }
            std::vector<OuterColDesc> louts;
            std::vector<OuterColDesc> routs;
            if (!TryCollectLogicalOutputs(setop->children[0].get(), louts) ||
                !TryCollectLogicalOutputs(setop->children[1].get(), routs) ||
                louts.size() != setop->output_names.size() ||
                routs.size() != setop->output_names.size()) {
                return false;
            }
            return CanPushDownDelimGet(setop->children[0].get(), false, outer_tables) &&
                   CanPushDownDelimGet(setop->children[1].get(), false, outer_tables);
        }
        default:
            return false;
    }
}

} // namespace


bool DecorrelateDependentJoin::FlattenDependentJoinWithDelimGet(
    std::unique_ptr<LogicalOperator>& plan,
    std::set<std::pair<size_t, size_t>>& out_zero_counts,
    std::map<std::pair<size_t, size_t>, EmptyGroupFallback>& out_empty_fallbacks) {
    out_zero_counts.clear();
    out_empty_fallbacks.clear();
    if (!plan ||
        plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
        return false;
    }

    auto* dependent_join = static_cast<LogicalComparisonJoin*>(plan.get());
    if (!dependent_join->IsDependent()) {
        return false;
    }
    if (dependent_join->join_type == JOIN_MARK && !dependent_join->conditions.empty()) {
        return false;
    }

    std::set<size_t> exposed_left_tables;
    CollectExposedOutputTables(plan->children[0].get(), exposed_left_tables);
    if (exposed_left_tables.empty()) {
        return false;
    }

    std::vector<LogicalProjection*> top_proj_chain;
    LogicalAggregate* top_ungrouped_agg = FindTopUngroupedAggregate(plan->children[1].get(), &top_proj_chain);
    if (top_ungrouped_agg != nullptr) {
        if (dependent_join->join_type == JOIN_LEFT && !dependent_join->conditions.empty()) {
            return false;
        }
        if (dependent_join->join_type != JOIN_SINGLE &&
            dependent_join->join_type != JOIN_INNER &&
            dependent_join->join_type != JOIN_LEFT) {
            return false;
        }
        std::set<size_t> cur_valid_tables = exposed_left_tables;
        cur_valid_tables.insert(top_ungrouped_agg->aggregate_index.index);
        for (auto it = top_proj_chain.rbegin(); it != top_proj_chain.rend(); ++it) {
            LogicalProjection* proj = *it;
            for (const auto& expr : proj->expressions) {
                if (!IsSafeEmptyGroupEvalExpr(expr.get(), cur_valid_tables)) {
                    return false;
                }
            }
            cur_valid_tables = {proj->table_index.index};
        }
    } else if (dependent_join->join_type != JOIN_INNER &&
               dependent_join->join_type != JOIN_LEFT &&
               dependent_join->join_type != JOIN_SINGLE &&
               dependent_join->join_type != JOIN_SEMI &&
               dependent_join->join_type != JOIN_ANTI &&
               dependent_join->join_type != JOIN_MARK) {
        return false;
    }

    std::vector<OuterColDesc> outer_descs;
    CollectOuterColumnDescriptors(plan->children[1].get(), exposed_left_tables, outer_descs);
    if (top_ungrouped_agg == nullptr && !dependent_join->conditions.empty()) {
        for (const auto& cond : dependent_join->conditions) {
            VisitColumnRefsInExpression(cond.get(), [&](BoundColumnRefExpression* cr) {
                if (exposed_left_tables.count(cr->binding.table_index.index) == 0) {
                    return;
                }
                for (const auto& existing : outer_descs) {
                    if (existing.binding.table_index.index == cr->binding.table_index.index &&
                        existing.binding.column_index.index == cr->binding.column_index.index) {
                        return;
                    }
                }
                OuterColDesc d;
                d.binding = cr->binding;
                d.name = cr->column_name.empty() ? ("outer" + std::to_string(outer_descs.size() + 1)) : cr->column_name;
                d.type = cr->return_type;
                outer_descs.push_back(std::move(d));
            });
        }
    }
    if (outer_descs.empty()) {
        return false;
    }
    for (const auto& od : outer_descs) {
        if (!od.type.IsValid() || !od.type.SupportsHashEq()) {
            return false;
        }
    }

    if (!CanPushDownDelimGet(plan->children[1].get(), top_ungrouped_agg != nullptr, exposed_left_tables)) {
        return false;
    }

    const size_t saved_flatten_next_ti = next_table_index_;
    auto saved_rhs = CloneLogicalOperatorTree(plan->children[1].get());
    auto saved_conds = CloneDecorrelateExprList(dependent_join->conditions);

    /* Separate pre-existing join conditions before mutating the right subtree so
     * regular SQL predicates are never evaluated under null_keys_match = true. */
    std::vector<std::unique_ptr<Expression>> post_inner_filters;
    if (!dependent_join->conditions.empty()) {
        if (dependent_join->join_type == JOIN_INNER) {
            post_inner_filters = std::move(dependent_join->conditions);
            dependent_join->conditions.clear();
        } else if (top_ungrouped_agg == nullptr &&
                   (dependent_join->join_type == JOIN_LEFT ||
                    dependent_join->join_type == JOIN_SEMI ||
                    dependent_join->join_type == JOIN_ANTI)) {
            auto wrapped_filter = std::make_unique<LogicalFilter>();
            wrapped_filter->estimated_cardinality = plan->children[1]->estimated_cardinality;
            wrapped_filter->expressions = std::move(dependent_join->conditions);
            wrapped_filter->children.push_back(std::move(plan->children[1]));
            plan->children[1] = std::move(wrapped_filter);
            dependent_join->conditions.clear();
        }
    }

    /* Snapshot ungrouped aggregate empty-group metadata BEFORE PushDownDelimGet
     * appends correlated delim columns onto top_proj / top_ungrouped_agg. */
    bool originally_ungrouped = (top_ungrouped_agg != nullptr);
    size_t top_proj_orig_expr_count = top_proj_chain.empty() ? 0 : top_proj_chain.front()->expressions.size();
    std::set<std::pair<size_t, size_t>> ungrouped_count_bindings;
    std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> agg_empty_defaults;
    std::vector<std::pair<size_t, std::unique_ptr<Expression>>> fallback_top_proj_entries;
    if (originally_ungrouped) {
        for (size_t idx = 0; idx < top_ungrouped_agg->expressions.size(); ++idx) {
            if (!top_ungrouped_agg->expressions[idx] ||
                top_ungrouped_agg->expressions[idx]->type != ExpressionType::BOUND_AGGREGATE) {
                continue;
            }
            auto* agg_expr = static_cast<BoundAggregateExpression*>(top_ungrouped_agg->expressions[idx].get());
            const std::pair<size_t, size_t> key{top_ungrouped_agg->aggregate_index.index, idx};
            const core::LogicalType ret_t = agg_expr->return_type;
            if (IsCountAggregateExpr(agg_expr)) {
                ungrouped_count_bindings.insert(key);
                const core::LogicalType cnt_t = ret_t.IsValid() ? ret_t : core::LogicalType::Bigint();
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Zero(cnt_t));
            } else {
                agg_empty_defaults[key] = std::make_unique<BoundConstantExpression>(core::Value::Null(ret_t));
            }
        }
        if (top_proj_chain.empty()) {
            out_zero_counts = ungrouped_count_bindings;
        } else {
            std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> layer_owned;
            std::map<std::pair<size_t, size_t>, Expression*> layer_ptrs;
            for (auto it = top_proj_chain.rbegin(); it != top_proj_chain.rend(); ++it) {
                LogicalProjection* proj = *it;
                std::map<std::pair<size_t, size_t>, std::unique_ptr<Expression>> next_owned;
                std::map<std::pair<size_t, size_t>, Expression*> next_ptrs;
                for (size_t p = 0; p < proj->expressions.size(); ++p) {
                    std::unique_ptr<Expression> composed = layer_ptrs.empty()
                        ? (proj->expressions[p] ? proj->expressions[p]->Copy() : nullptr)
                        : CloneExpressionWithExpressionReplacements(proj->expressions[p].get(), layer_ptrs);
                    const std::pair<size_t, size_t> key{proj->table_index.index, p};
                    next_ptrs[key] = composed.get();
                    next_owned[key] = std::move(composed);
                }
                layer_owned = std::move(next_owned);
                layer_ptrs = std::move(next_ptrs);
            }

            std::map<std::pair<size_t, size_t>, Expression*> default_ptrs;
            for (const auto& kv : agg_empty_defaults) {
                default_ptrs[kv.first] = kv.second.get();
            }

            LogicalProjection* top_proj = top_proj_chain.front();
            for (size_t p = 0; p < top_proj_orig_expr_count; ++p) {
                const std::pair<size_t, size_t> out_key{top_proj->table_index.index, p};
                Expression* composed = layer_ptrs[out_key];
                if (!composed) {
                    continue;
                }
                if (composed->type == ExpressionType::BOUND_COLUMN_REF) {
                    const auto* cr = static_cast<const BoundColumnRefExpression*>(composed);
                    if (ungrouped_count_bindings.count(
                            {cr->binding.table_index.index, cr->binding.column_index.index})) {
                        out_zero_counts.insert(out_key);
                    }
                    continue;
                }
                auto empty_expr = CloneExpressionWithExpressionReplacements(composed, default_ptrs);
                if (empty_expr) {
                    if (top_proj->expressions[p] && top_proj->expressions[p]->return_type.IsValid()) {
                        empty_expr->return_type = top_proj->expressions[p]->return_type;
                    }
                    fallback_top_proj_entries.emplace_back(p, std::move(empty_expr));
                }
            }
        }
    }

    /* Compute delim_get cardinality from the outer relation statistics. */
    RelationStatisticsHelper statistics_helper(stats_provider_);
    auto outer_stats = statistics_helper.Extract(*plan->children[0]);
    size_t delim_cardinality = std::max<size_t>(1, outer_stats.cardinality);
    double correlated_distinct = 1.0;
    bool used_outer_stats = false;
    for (const auto& od : outer_descs) {
        auto distinct_upper_bound = FindBindingDistinctUpperBound(
            *plan->children[0], od.binding, statistics_helper);
        if (distinct_upper_bound == 0) {
            auto column = statistics_helper.LookupColumnStats(outer_stats, od.binding);
            if (!column.HasStats() || column.distinct.distinct_count == 0) {
                continue;
            }
            distinct_upper_bound = column.distinct.distinct_count;
        }
        correlated_distinct *= static_cast<double>(distinct_upper_bound);
        used_outer_stats = true;
    }
    if (used_outer_stats) {
        delim_cardinality = std::min(
            delim_cardinality,
            std::max<size_t>(1, static_cast<size_t>(std::ceil(correlated_distinct))));
    }

    auto make_delim_get = [&](std::vector<ColumnBinding>& out_bindings) -> std::unique_ptr<LogicalDelimGet> {
        const TableIndex delim_ti = AllocateTableIndex();
        auto dg = std::make_unique<LogicalDelimGet>(delim_ti);
        dg->estimated_cardinality = delim_cardinality;
        out_bindings.clear();
        out_bindings.reserve(outer_descs.size());
        for (size_t i = 0; i < outer_descs.size(); ++i) {
            ColumnBinding b{delim_ti, ProjectionIndex{i}};
            dg->correlated_columns.push_back(b);
            dg->outer_bindings.push_back(outer_descs[i].binding);
            dg->output_names.push_back(outer_descs[i].name);
            dg->output_types.push_back(outer_descs[i].type);
            out_bindings.push_back(b);
        }
        return dg;
    };

    auto build_replacements = [&](const std::vector<ColumnBinding>& delim_bindings) {
        std::map<std::pair<size_t, size_t>, ColumnBinding> map;
        for (size_t i = 0; i < outer_descs.size(); ++i) {
            map[{outer_descs[i].binding.table_index.index, outer_descs[i].binding.column_index.index}] =
                delim_bindings[i];
        }
        return map;
    };

    std::function<bool(std::unique_ptr<LogicalOperator>&, bool, std::vector<ColumnBinding>&)> push_down =
        [&](std::unique_ptr<LogicalOperator>& node,
            bool allow_ungrouped_agg,
            std::vector<ColumnBinding>& out_delim_bindings) -> bool {
            if (!node) {
                return false;
            }
            switch (node->type) {
                case LogicalOperatorType::LOGICAL_DUMMY: {
                    auto dg = make_delim_get(out_delim_bindings);
                    const auto* dummy = static_cast<const LogicalDummyScan*>(node.get());
                    if (SubtreeReferencesAnyTable(plan->children[1].get(), {dummy->table_index.index})) {
                        auto cp = std::make_unique<LogicalCrossProduct>();
                        cp->estimated_cardinality = delim_cardinality;
                        cp->children.push_back(std::move(node));
                        cp->children.push_back(std::move(dg));
                        node = std::move(cp);
                    } else {
                        node = std::move(dg);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_GET: {
                    auto* get = static_cast<LogicalGet*>(node.get());
                    std::vector<std::unique_ptr<Expression>> corr_filters;
                    std::vector<std::unique_ptr<Expression>> keep_filters;
                    SplitConjunctions(get->filters);
                    for (auto& f : get->filters) {
                        if (ExpressionReferencesAnyAllowedTable(f.get(), exposed_left_tables)) {
                            corr_filters.push_back(std::move(f));
                        } else {
                            keep_filters.push_back(std::move(f));
                        }
                    }
                    get->filters = std::move(keep_filters);
                    auto dg = make_delim_get(out_delim_bindings);
                    auto cp = std::make_unique<LogicalCrossProduct>();
                    cp->estimated_cardinality =
                        SaturatingCardinalityMul(std::max<size_t>(1, node->estimated_cardinality), delim_cardinality);
                    cp->children.push_back(std::move(node));
                    cp->children.push_back(std::move(dg));
                    node = std::move(cp);
                    if (!corr_filters.empty()) {
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& f : corr_filters) {
                            RewriteExprBindingsInPlace(f.get(), rep);
                        }
                        auto flt = std::make_unique<LogicalFilter>();
                        flt->estimated_cardinality = node->estimated_cardinality;
                        flt->expressions = std::move(corr_filters);
                        flt->children.push_back(std::move(node));
                        node = std::move(flt);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_VALUES:
                case LogicalOperatorType::LOGICAL_CTE_REF:
                case LogicalOperatorType::LOGICAL_DELIM_GET: {
                    auto dg = make_delim_get(out_delim_bindings);
                    auto cp = std::make_unique<LogicalCrossProduct>();
                    cp->estimated_cardinality =
                        SaturatingCardinalityMul(std::max<size_t>(1, node->estimated_cardinality), delim_cardinality);
                    cp->children.push_back(std::move(node));
                    cp->children.push_back(std::move(dg));
                    node = std::move(cp);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_FILTER: {
                    auto* flt = static_cast<LogicalFilter*>(node.get());
                    if (flt->children.size() != 1 || !push_down(flt->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& expr : flt->expressions) {
                        RewriteExprBindingsInPlace(expr.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_PROJECTION: {
                    auto* proj = static_cast<LogicalProjection*>(node.get());
                    if (proj->children.size() != 1 ||
                        !push_down(proj->children[0], allow_ungrouped_agg, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& expr : proj->expressions) {
                        RewriteExprBindingsInPlace(expr.get(), rep);
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const ColumnBinding src_b = out_delim_bindings[i];
                        ssize_t existing_idx = -1;
                        for (size_t p = 0; p < proj->expressions.size(); ++p) {
                            if (proj->expressions[p] &&
                                proj->expressions[p]->type == ExpressionType::BOUND_COLUMN_REF) {
                                const auto* cr = static_cast<const BoundColumnRefExpression*>(proj->expressions[p].get());
                                if (cr->binding.table_index.index == src_b.table_index.index &&
                                    cr->binding.column_index.index == src_b.column_index.index) {
                                    existing_idx = static_cast<ssize_t>(p);
                                    break;
                                }
                            }
                        }
                        if (existing_idx < 0) {
                            existing_idx = static_cast<ssize_t>(proj->expressions.size());
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                src_b, "delim", outer_descs[i].name, outer_descs[i].type));
                            proj->output_names.push_back(outer_descs[i].name);
                        }
                        out_delim_bindings[i] = ColumnBinding{
                            proj->table_index, ProjectionIndex{static_cast<size_t>(existing_idx)}};
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
                    auto* agg = static_cast<LogicalAggregate*>(node.get());
                    if (agg->children.size() != 1 || (agg->groups.empty() && !allow_ungrouped_agg)) {
                        return false;
                    }
                    if (!push_down(agg->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& g : agg->groups) {
                        RewriteExprBindingsInPlace(g.get(), rep);
                    }
                    for (auto& e : agg->expressions) {
                        RewriteExprBindingsInPlace(e.get(), rep);
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const ColumnBinding src_b = out_delim_bindings[i];
                        ssize_t existing_grp = -1;
                        for (size_t g = 0; g < agg->groups.size(); ++g) {
                            if (agg->groups[g] && agg->groups[g]->type == ExpressionType::BOUND_COLUMN_REF) {
                                const auto* cr = static_cast<const BoundColumnRefExpression*>(agg->groups[g].get());
                                if (cr->binding.table_index.index == src_b.table_index.index &&
                                    cr->binding.column_index.index == src_b.column_index.index) {
                                    existing_grp = static_cast<ssize_t>(g);
                                    break;
                                }
                            }
                        }
                        if (existing_grp < 0) {
                            existing_grp = static_cast<ssize_t>(agg->groups.size());
                            agg->groups.push_back(std::make_unique<BoundColumnRefExpression>(
                                src_b, "delim", outer_descs[i].name, outer_descs[i].type));
                            agg->group_names.push_back(outer_descs[i].name);
                        }
                        out_delim_bindings[i] = ColumnBinding{
                            agg->group_index, ProjectionIndex{static_cast<size_t>(existing_grp)}};
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_DISTINCT: {
                    auto* distinct = static_cast<LogicalDistinct*>(node.get());
                    if (distinct->children.size() != 1 || !push_down(distinct->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& e : distinct->expressions) {
                        RewriteExprBindingsInPlace(e.get(), rep);
                    }
                    std::set<std::pair<size_t, size_t>> seen_dist;
                    for (const auto& e : distinct->expressions) {
                        if (e && e->type == ExpressionType::BOUND_COLUMN_REF) {
                            const auto* cr = static_cast<const BoundColumnRefExpression*>(e.get());
                            seen_dist.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                        }
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const auto& b = out_delim_bindings[i];
                        if (seen_dist.insert({b.table_index.index, b.column_index.index}).second) {
                            distinct->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                b, "delim", outer_descs[i].name, outer_descs[i].type));
                        }
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_ORDER: {
                    auto* ord = static_cast<LogicalOrder*>(node.get());
                    if (ord->children.size() != 1 || !push_down(ord->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& o : ord->orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_WINDOW: {
                    auto* win = static_cast<LogicalWindow*>(node.get());
                    if (win->children.size() != 1 || !push_down(win->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& p : win->partitions) {
                        RewriteExprBindingsInPlace(p.get(), rep);
                    }
                    for (auto& o : win->orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    for (auto& we : win->window_exprs) {
                        for (auto& a : we.args) {
                            RewriteExprBindingsInPlace(a.get(), rep);
                        }
                        RewriteExprBindingsInPlace(we.filter_expr.get(), rep);
                    }
                    std::set<std::pair<size_t, size_t>> seen_parts;
                    for (const auto& p : win->partitions) {
                        if (p && p->type == ExpressionType::BOUND_COLUMN_REF) {
                            const auto* cr = static_cast<const BoundColumnRefExpression*>(p.get());
                            seen_parts.insert({cr->binding.table_index.index, cr->binding.column_index.index});
                        }
                    }
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        const auto& b = out_delim_bindings[i];
                        if (seen_parts.insert({b.table_index.index, b.column_index.index}).second) {
                            win->partitions.push_back(std::make_unique<BoundColumnRefExpression>(
                                b, "delim", outer_descs[i].name, outer_descs[i].type));
                        }
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_EXPAND_ROWS: {
                    auto* exp = static_cast<LogicalExpandRows*>(node.get());
                    if (exp->children.size() != 1 || !push_down(exp->children[0], false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    RewriteExprBindingsInPlace(exp->repeat_count.get(), rep);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_LIMIT: {
                    auto* lim = static_cast<LogicalLimit*>(node.get());
                    Expression* eff_count = nullptr;
                    Expression* eff_offset = nullptr;
                    if (!ValidateDecorrelatedLimitSpecs(lim, eff_count, eff_offset)) {
                        return false;
                    }
                    int64_t const_limit_val = -1;
                    bool have_const_limit = false;
                    size_t clamped_card = std::max<size_t>(1, node->estimated_cardinality);
                    if (!lim->limit_with_ties && eff_count != nullptr &&
                        eff_count->type == ExpressionType::BOUND_CONSTANT) {
                        const auto* c = static_cast<const BoundConstantExpression*>(eff_count);
                        if (!c->IsNull()) {
                            int64_t lv = -1;
                            bool have_lv = false;
                            if (c->val.HasInt64()) {
                                lv = c->val.GetInt64();
                                have_lv = true;
                            } else if (!c->Text().empty()) {
                                char* endp = nullptr;
                                errno = 0;
                                const long long parsed = std::strtoll(c->Text().c_str(), &endp, 10);
                                if (errno == 0 && endp != c->Text().c_str() && *endp == '\0') {
                                    lv = static_cast<int64_t>(parsed);
                                    have_lv = true;
                                }
                            }
                            if (have_lv && lv >= 0) {
                                const_limit_val = lv;
                                have_const_limit = true;
                                clamped_card = std::min<size_t>(
                                    clamped_card,
                                    std::max<size_t>(1, static_cast<size_t>(lv)));
                            }
                        }
                    }
                    if (!SubtreeReferencesAnyTable(node.get(), exposed_left_tables)) {
                        if (have_const_limit && const_limit_val > 0 &&
                            lim->children.size() == 1 && lim->children[0]) {
                            CapUncorrelatedCrossArmsUnderLimit(lim->children[0], const_limit_val);
                        }
                        auto dg = make_delim_get(out_delim_bindings);
                        auto cp = std::make_unique<LogicalCrossProduct>();
                        cp->estimated_cardinality = SaturatingCardinalityMul(clamped_card, delim_cardinality);
                        cp->children.push_back(std::move(dg));
                        cp->children.push_back(std::move(node));
                        node = std::move(cp);
                        return true;
                    }
                    if (!lim->limit_with_ties && eff_offset == nullptr &&
                        !ExpressionReferencesAnyAllowedTable(lim->limit_count.get(), exposed_left_tables) &&
                        !ExpressionReferencesAnyAllowedTable(lim->limit_offset.get(), exposed_left_tables) &&
                        lim->children.size() == 1 && lim->children[0]) {
                        const bool has_top_proj =
                            lim->children[0]->type == LogicalOperatorType::LOGICAL_PROJECTION &&
                            lim->children[0]->children.size() == 1 &&
                            lim->children[0]->children[0] != nullptr;
                        bool top_proj_outer_exprs_safe = true;
                        if (has_top_proj) {
                            const auto* cand_proj = static_cast<const LogicalProjection*>(lim->children[0].get());
                            for (const auto& pe : cand_proj->expressions) {
                                if (ExpressionReferencesAnyAllowedTable(pe.get(), exposed_left_tables) &&
                                    !IsGuaranteedNonThrowingOptimizerExpr(pe.get())) {
                                    top_proj_outer_exprs_safe = false;
                                    break;
                                }
                            }
                        }
                        const LogicalOperator* sub_below_proj = has_top_proj
                            ? lim->children[0]->children[0].get()
                            : lim->children[0].get();
                        if (top_proj_outer_exprs_safe &&
                            CanExtractPureOuterPredicatesFromSubtree(sub_below_proj, exposed_left_tables)) {
                            std::unique_ptr<LogicalOperator> proj_node;
                            LogicalProjection* proj = nullptr;
                            if (has_top_proj) {
                                proj_node = std::move(lim->children[0]);
                                proj = static_cast<LogicalProjection*>(proj_node.get());
                                lim->children[0] = std::move(proj->children[0]);
                            }
                            std::vector<std::unique_ptr<Expression>> outer_only_preds;
                            ExtractPureOuterPredicatesFromSubtree(
                                lim->children[0], exposed_left_tables, outer_only_preds);
                            if (have_const_limit && const_limit_val > 0) {
                                CapUncorrelatedCrossArmsUnderLimit(lim->children[0], const_limit_val);
                            }
                            lim->estimated_cardinality = clamped_card;
                            std::unique_ptr<LogicalOperator> dg_side = make_delim_get(out_delim_bindings);
                            auto rep = build_replacements(out_delim_bindings);
                            if (!outer_only_preds.empty()) {
                                for (auto& p : outer_only_preds) {
                                    RewriteExprBindingsInPlace(p.get(), rep);
                                }
                                auto dg_flt = std::make_unique<LogicalFilter>();
                                dg_flt->estimated_cardinality = delim_cardinality;
                                dg_flt->expressions = std::move(outer_only_preds);
                                dg_flt->children.push_back(std::move(dg_side));
                                dg_side = std::move(dg_flt);
                            }
                            auto cp = std::make_unique<LogicalCrossProduct>();
                            cp->estimated_cardinality = SaturatingCardinalityMul(clamped_card, delim_cardinality);
                            cp->children.push_back(std::move(dg_side));
                            cp->children.push_back(std::move(node));
                            if (proj != nullptr) {
                                for (auto& expr : proj->expressions) {
                                    RewriteExprBindingsInPlace(expr.get(), rep);
                                }
                                for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                                    const ColumnBinding src_b = out_delim_bindings[i];
                                    ssize_t existing_idx = -1;
                                    for (size_t p = 0; p < proj->expressions.size(); ++p) {
                                        if (proj->expressions[p] &&
                                            proj->expressions[p]->type == ExpressionType::BOUND_COLUMN_REF) {
                                            const auto* cr = static_cast<const BoundColumnRefExpression*>(proj->expressions[p].get());
                                            if (cr->binding.table_index.index == src_b.table_index.index &&
                                                cr->binding.column_index.index == src_b.column_index.index) {
                                                existing_idx = static_cast<ssize_t>(p);
                                                break;
                                            }
                                        }
                                    }
                                    if (existing_idx < 0) {
                                        existing_idx = static_cast<ssize_t>(proj->expressions.size());
                                        proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                            src_b, "delim", outer_descs[i].name, outer_descs[i].type));
                                        proj->output_names.push_back(outer_descs[i].name);
                                    }
                                    out_delim_bindings[i] = ColumnBinding{
                                        proj->table_index, ProjectionIndex{static_cast<size_t>(existing_idx)}};
                                }
                                proj->estimated_cardinality = cp->estimated_cardinality;
                                proj->children[0] = std::move(cp);
                                node = std::move(proj_node);
                            } else {
                                node = std::move(cp);
                            }
                            return true;
                        }
                    }
                    std::vector<OrderByNode> orders;
                    std::unique_ptr<LogicalOperator> base = std::move(lim->children[0]);
                    std::unique_ptr<LogicalOperator> order_holder;
                    if (base && base->type == LogicalOperatorType::LOGICAL_ORDER) {
                        auto* ord = static_cast<LogicalOrder*>(base.get());
                        orders = CloneDecorrelatedOrders(ord->orders);
                        order_holder = std::move(base);
                        base = std::move(ord->children[0]);
                    }
                    if (!push_down(base, false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& o : orders) {
                        RewriteExprBindingsInPlace(o.expression.get(), rep);
                    }
                    if (eff_count == nullptr && eff_offset == nullptr) {
                        if (order_holder) {
                            auto* ord = static_cast<LogicalOrder*>(order_holder.get());
                            ord->orders = std::move(orders);
                            ord->children[0] = std::move(base);
                            node = std::move(order_holder);
                        } else {
                            node = std::move(base);
                        }
                        return true;
                    }
                    const TableIndex win_ti = AllocateTableIndex();
                    auto rownum_filter = BuildDecorrelatedLimitRowNumberFilter(eff_count, eff_offset, win_ti);
                    if (!rownum_filter) {
                        return false;
                    }
                    auto win = std::make_unique<LogicalWindow>(win_ti);
                    win->estimated_cardinality = base->estimated_cardinality;
                    const bool use_rank = lim->limit_with_ties;
                    WindowExprNode wn;
                    wn.function_name = use_rank ? "rank" : "row_number";
                    wn.kind = use_rank ? WindowFunctionKind::RANK : WindowFunctionKind::ROW_NUMBER;
                    wn.return_type = core::LogicalType::Bigint();
                    wn.output_name = "limit_rownum";
                    win->function_names.push_back(wn.function_name);
                    win->output_names.push_back(wn.output_name);
                    win->window_exprs.push_back(std::move(wn));
                    for (size_t i = 0; i < out_delim_bindings.size(); ++i) {
                        win->partitions.push_back(std::make_unique<BoundColumnRefExpression>(
                            out_delim_bindings[i], "delim", outer_descs[i].name, outer_descs[i].type));
                    }
                    win->orders = std::move(orders);
                    win->children.push_back(std::move(base));

                    auto flt = std::make_unique<LogicalFilter>();
                    flt->estimated_cardinality = node->estimated_cardinality;
                    flt->expressions.push_back(std::move(rownum_filter));
                    flt->children.push_back(std::move(win));
                    node = std::move(flt);
                    return true;
                }
                case LogicalOperatorType::LOGICAL_CROSS_PRODUCT: {
                    if (node->children.size() != 2) {
                        return false;
                    }
                    const bool left_corr = SubtreeReferencesAnyTable(node->children[0].get(), exposed_left_tables);
                    const bool right_corr = SubtreeReferencesAnyTable(node->children[1].get(), exposed_left_tables);
                    if (left_corr && right_corr) {
                        std::vector<ColumnBinding> left_delim;
                        std::vector<ColumnBinding> right_delim;
                        if (!push_down(node->children[0], false, left_delim) ||
                            !push_down(node->children[1], false, right_delim)) {
                            return false;
                        }
                        auto eq_join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
                        eq_join->null_keys_match = true;
                        eq_join->estimated_cardinality = node->estimated_cardinality;
                        eq_join->children.push_back(std::move(node->children[0]));
                        eq_join->children.push_back(std::move(node->children[1]));
                        for (size_t i = 0; i < outer_descs.size(); ++i) {
                            auto lref = std::make_unique<BoundColumnRefExpression>(
                                left_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            auto rref = std::make_unique<BoundColumnRefExpression>(
                                right_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            eq_join->conditions.push_back(
                                MakeBoundComparison("=", std::move(lref), std::move(rref)));
                        }
                        node = std::move(eq_join);
                        out_delim_bindings = std::move(left_delim);
                        return true;
                    }
                    if (right_corr) {
                        return push_down(node->children[1], false, out_delim_bindings);
                    }
                    return push_down(node->children[0], false, out_delim_bindings);
                }
                case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
                    auto* join = static_cast<LogicalComparisonJoin*>(node.get());
                    if (join->children.size() != 2) {
                        return false;
                    }
                    if (join->IsDependent()) {
                        auto* dep = join;
                        if (!push_down(dep->children[0], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : dep->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        RewriteSubtreeBindingsInPlace(dep->children[1].get(), rep);
                        for (const auto& new_b : out_delim_bindings) {
                            if (!SubtreeReferencesBinding(dep->children[1].get(), new_b)) {
                                continue;
                            }
                            bool already = false;
                            for (const auto& cur_b : dep->correlated_columns) {
                                if (cur_b.table_index.index == new_b.table_index.index &&
                                    cur_b.column_index.index == new_b.column_index.index) {
                                    already = true;
                                    break;
                                }
                            }
                            if (!already) {
                                dep->correlated_columns.push_back(new_b);
                            }
                        }
                        return true;
                    }
                    const bool left_corr = SubtreeReferencesAnyTable(join->children[0].get(), exposed_left_tables);
                    const bool right_corr = SubtreeReferencesAnyTable(join->children[1].get(), exposed_left_tables);
                    if (join->join_type == JOIN_RIGHT) {
                        if (left_corr || !push_down(join->children[1], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : join->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        return true;
                    }
                    if (join->join_type != JOIN_INNER) {
                        if (right_corr || !push_down(join->children[0], false, out_delim_bindings)) {
                            return false;
                        }
                        auto rep = build_replacements(out_delim_bindings);
                        for (auto& cond : join->conditions) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        return true;
                    }
                    if (left_corr && right_corr) {
                        std::vector<ColumnBinding> left_delim;
                        std::vector<ColumnBinding> right_delim;
                        if (!push_down(join->children[0], false, left_delim) ||
                            !push_down(join->children[1], false, right_delim)) {
                            return false;
                        }
                        std::vector<std::unique_ptr<Expression>> orig_conds = std::move(join->conditions);
                        join->conditions.clear();
                        auto rep = build_replacements(left_delim);
                        for (auto& cond : orig_conds) {
                            RewriteExprBindingsInPlace(cond.get(), rep);
                        }
                        join->null_keys_match = true;
                        for (size_t i = 0; i < outer_descs.size(); ++i) {
                            auto lref = std::make_unique<BoundColumnRefExpression>(
                                left_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            auto rref = std::make_unique<BoundColumnRefExpression>(
                                right_delim[i], "delim", outer_descs[i].name, outer_descs[i].type);
                            join->conditions.push_back(
                                MakeBoundComparison("=", std::move(lref), std::move(rref)));
                        }
                        if (!orig_conds.empty()) {
                            auto flt = std::make_unique<LogicalFilter>();
                            flt->estimated_cardinality = node->estimated_cardinality;
                            flt->expressions = std::move(orig_conds);
                            flt->children.push_back(std::move(node));
                            node = std::move(flt);
                        }
                        out_delim_bindings = std::move(left_delim);
                        return true;
                    }
                    if (!left_corr && !right_corr) {
                        SplitConjunctionList(join->conditions);
                        std::vector<std::unique_ptr<Expression>> uncorr_conds;
                        std::vector<std::unique_ptr<Expression>> pure_outer_conds;
                        std::vector<std::unique_ptr<Expression>> mixed_corr_conds;
                        for (auto& cond : join->conditions) {
                            if (!ExpressionReferencesAnyAllowedTable(cond.get(), exposed_left_tables)) {
                                uncorr_conds.push_back(std::move(cond));
                            } else if (IsPureOuterOnlyExpr(cond.get(), exposed_left_tables)) {
                                pure_outer_conds.push_back(std::move(cond));
                            } else {
                                mixed_corr_conds.push_back(std::move(cond));
                            }
                        }
                        join->conditions = std::move(uncorr_conds);
                        std::unique_ptr<LogicalOperator> inner_join_side = std::move(node);
                        if (join->conditions.empty()) {
                            auto inner_cp = std::make_unique<LogicalCrossProduct>();
                            inner_cp->estimated_cardinality = SaturatingCardinalityMul(
                                std::max<size_t>(1, join->children[0]->estimated_cardinality),
                                std::max<size_t>(1, join->children[1]->estimated_cardinality));
                            inner_cp->children.push_back(std::move(join->children[0]));
                            inner_cp->children.push_back(std::move(join->children[1]));
                            inner_join_side = std::move(inner_cp);
                        }
                        std::unique_ptr<LogicalOperator> dg_side = make_delim_get(out_delim_bindings);
                        auto rep = build_replacements(out_delim_bindings);
                        if (!pure_outer_conds.empty()) {
                            for (auto& p : pure_outer_conds) {
                                RewriteExprBindingsInPlace(p.get(), rep);
                            }
                            auto dg_flt = std::make_unique<LogicalFilter>();
                            dg_flt->estimated_cardinality = delim_cardinality;
                            dg_flt->expressions = std::move(pure_outer_conds);
                            dg_flt->children.push_back(std::move(dg_side));
                            dg_side = std::move(dg_flt);
                        }
                        auto cp = std::make_unique<LogicalCrossProduct>();
                        cp->estimated_cardinality = SaturatingCardinalityMul(
                            std::max<size_t>(1, inner_join_side->estimated_cardinality), delim_cardinality);
                        cp->children.push_back(std::move(dg_side));
                        cp->children.push_back(std::move(inner_join_side));
                        node = std::move(cp);
                        if (!mixed_corr_conds.empty()) {
                            for (auto& m : mixed_corr_conds) {
                                RewriteExprBindingsInPlace(m.get(), rep);
                            }
                            auto flt = std::make_unique<LogicalFilter>();
                            flt->estimated_cardinality = node->estimated_cardinality;
                            flt->expressions = std::move(mixed_corr_conds);
                            flt->children.push_back(std::move(node));
                            node = std::move(flt);
                        }
                        return true;
                    }
                    std::unique_ptr<LogicalOperator>& chosen = right_corr ? join->children[1] : join->children[0];
                    if (!push_down(chosen, false, out_delim_bindings)) {
                        return false;
                    }
                    auto rep = build_replacements(out_delim_bindings);
                    for (auto& cond : join->conditions) {
                        RewriteExprBindingsInPlace(cond.get(), rep);
                    }
                    return true;
                }
                case LogicalOperatorType::LOGICAL_SET_OPERATION: {
                    auto* setop = static_cast<LogicalSetOperation*>(node.get());
                    if (setop->setop_type != SetOperationType::UNION || !setop->all ||
                        setop->children.size() != 2) {
                        return false;
                    }
                    std::vector<OuterColDesc> louts;
                    std::vector<OuterColDesc> routs;
                    if (!TryCollectLogicalOutputs(setop->children[0].get(), louts) ||
                        !TryCollectLogicalOutputs(setop->children[1].get(), routs)) {
                        return false;
                    }
                    const size_t orig_width = setop->output_names.size();
                    std::vector<ColumnBinding> left_delim;
                    std::vector<ColumnBinding> right_delim;
                    if (!push_down(setop->children[0], false, left_delim) ||
                        !push_down(setop->children[1], false, right_delim)) {
                        return false;
                    }
                    auto wrap_branch = [&](std::unique_ptr<LogicalOperator>& branch,
                                           const std::vector<OuterColDesc>& orig_cols,
                                           const std::vector<ColumnBinding>& delim_cols) {
                        auto proj = std::make_unique<LogicalProjection>(AllocateTableIndex());
                        proj->estimated_cardinality = branch->estimated_cardinality;
                        for (size_t i = 0; i < orig_cols.size(); ++i) {
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                orig_cols[i].binding, "setop_br", orig_cols[i].name, orig_cols[i].type));
                            proj->output_names.push_back(orig_cols[i].name);
                        }
                        for (size_t i = 0; i < delim_cols.size(); ++i) {
                            proj->expressions.push_back(std::make_unique<BoundColumnRefExpression>(
                                delim_cols[i], "delim", outer_descs[i].name, outer_descs[i].type));
                            proj->output_names.push_back(outer_descs[i].name);
                        }
                        proj->children.push_back(std::move(branch));
                        branch = std::move(proj);
                    };
                    wrap_branch(setop->children[0], louts, left_delim);
                    wrap_branch(setop->children[1], routs, right_delim);
                    out_delim_bindings.clear();
                    out_delim_bindings.reserve(outer_descs.size());
                    for (size_t i = 0; i < outer_descs.size(); ++i) {
                        setop->output_names.push_back(outer_descs[i].name);
                        setop->output_types.push_back(outer_descs[i].type);
                        out_delim_bindings.push_back(ColumnBinding{
                            setop->table_index, ProjectionIndex{orig_width + i}});
                    }
                    return true;
                }
                default:
                    return false;
            }
        };

    std::vector<ColumnBinding> right_delim_bindings;
    if (dependent_join->join_type == JOIN_SINGLE &&
        !dependent_join->null_aware_mark &&
        dependent_join->conditions.empty() &&
        post_inner_filters.empty()) {
        bool pure_outer_single = false;
        if (top_ungrouped_agg != nullptr) {
            bool agg_or_proj_has_outer = false;
            for (const LogicalProjection* proj : top_proj_chain) {
                for (const auto& e : proj->expressions) {
                    if (ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables)) {
                        agg_or_proj_has_outer = true;
                        break;
                    }
                }
                if (agg_or_proj_has_outer) {
                    break;
                }
            }
            if (!agg_or_proj_has_outer) {
                for (const auto& e : top_ungrouped_agg->expressions) {
                    if (ExpressionReferencesAnyAllowedTable(e.get(), exposed_left_tables)) {
                        agg_or_proj_has_outer = true;
                        break;
                    }
                }
            }
            if (!agg_or_proj_has_outer &&
                top_ungrouped_agg->children.size() == 1 &&
                top_ungrouped_agg->children[0] &&
                CanExtractPureOuterPredicatesFromSubtree(
                    top_ungrouped_agg->children[0].get(), exposed_left_tables)) {
                pure_outer_single = true;
            }
        } else if (CanExtractPureOuterPredicatesFromSubtree(
                       plan->children[1].get(), exposed_left_tables)) {
            pure_outer_single = true;
        }
        if (pure_outer_single) {
            std::vector<std::unique_ptr<Expression>> outer_only_preds;
            if (top_ungrouped_agg != nullptr) {
                ExtractPureOuterPredicatesFromSubtree(
                    top_ungrouped_agg->children[0], exposed_left_tables, outer_only_preds);
            } else {
                ExtractPureOuterPredicatesFromSubtree(
                    plan->children[1], exposed_left_tables, outer_only_preds);
            }
            if (!outer_only_preds.empty() &&
                !SubtreeReferencesAnyTable(plan->children[1].get(), exposed_left_tables)) {
                std::unique_ptr<LogicalOperator> dg_side = make_delim_get(right_delim_bindings);
                auto rep = build_replacements(right_delim_bindings);
                for (auto& p : outer_only_preds) {
                    RewriteExprBindingsInPlace(p.get(), rep);
                }
                auto dg_flt = std::make_unique<LogicalFilter>();
                dg_flt->estimated_cardinality = delim_cardinality;
                dg_flt->expressions = std::move(outer_only_preds);
                dg_flt->children.push_back(std::move(dg_side));

                auto gate_lim = std::make_unique<LogicalLimit>();
                gate_lim->estimated_cardinality = 1;
                gate_lim->limit_count =
                    std::make_unique<BoundConstantExpression>(core::Value::Bigint(1));
                gate_lim->children.push_back(std::move(dg_flt));

                const size_t rhs_card = plan->children[1]->estimated_cardinality;
                auto cp = std::make_unique<LogicalCrossProduct>();
                cp->estimated_cardinality = rhs_card;
                cp->children.push_back(std::move(gate_lim));
                cp->children.push_back(std::move(plan->children[1]));
                plan->children[1] = std::move(cp);

                dependent_join->correlated_columns.clear();
                dependent_join->correlated_columns.reserve(outer_descs.size());
                for (const auto& od : outer_descs) {
                    dependent_join->correlated_columns.push_back(od.binding);
                }
                dependent_join->conditions.clear();
                dependent_join->correlation_mode = CorrelationMode::DELIM;
                dependent_join->null_keys_match = false;
                return true;
            }
        }
    }

    bool handled_pure_outer_semi_anti_mark = false;
    if ((dependent_join->join_type == JOIN_MARK ||
         dependent_join->join_type == JOIN_SEMI ||
         dependent_join->join_type == JOIN_ANTI) &&
        !dependent_join->null_aware_mark &&
        dependent_join->conditions.empty() &&
        top_ungrouped_agg == nullptr &&
        !originally_ungrouped) {
        std::vector<std::unique_ptr<Expression>> outer_only_preds;
        bool matched_guard_extract = false;
        if (IsSubplanGuaranteedNonThrowing(plan->children[1].get(), true) &&
            CanExtractPureOuterPredicatesFromSubtree(plan->children[1].get(), exposed_left_tables)) {
            ExtractPureOuterPredicatesFromSubtree(
                plan->children[1], exposed_left_tables, outer_only_preds);
            matched_guard_extract = true;
        } else {
            bool saw_guarded_case = false;
            bool saw_outer_guard = false;
            if (CanUnwrapGuardedOuterPredicates(
                    plan->children[1].get(), exposed_left_tables, saw_guarded_case, saw_outer_guard) &&
                saw_guarded_case && saw_outer_guard) {
                UnwrapGuardedOuterPredicates(
                    plan->children[1], exposed_left_tables, outer_only_preds);
                matched_guard_extract = !outer_only_preds.empty();
            }
        }
        if (matched_guard_extract) {
            CapUncorrelatedCrossArmsUnderLimit(plan->children[1], 1);
            auto one_lim = std::make_unique<LogicalLimit>();
            one_lim->estimated_cardinality = 1;
            one_lim->limit_count =
                std::make_unique<BoundConstantExpression>(core::Value::Bigint(1));
            one_lim->children.push_back(std::move(plan->children[1]));

            std::unique_ptr<LogicalOperator> dg_side = make_delim_get(right_delim_bindings);
            auto rep = build_replacements(right_delim_bindings);
            if (!outer_only_preds.empty()) {
                for (auto& p : outer_only_preds) {
                    RewriteExprBindingsInPlace(p.get(), rep);
                }
                auto dg_flt = std::make_unique<LogicalFilter>();
                dg_flt->estimated_cardinality = delim_cardinality;
                dg_flt->expressions = std::move(outer_only_preds);
                dg_flt->children.push_back(std::move(dg_side));
                dg_side = std::move(dg_flt);
            }
            auto cp = std::make_unique<LogicalCrossProduct>();
            cp->estimated_cardinality = delim_cardinality;
            cp->children.push_back(std::move(dg_side));
            cp->children.push_back(std::move(one_lim));
            plan->children[1] = std::move(cp);
            handled_pure_outer_semi_anti_mark = (right_delim_bindings.size() == outer_descs.size());
        }
    }
    if (!handled_pure_outer_semi_anti_mark &&
        (!push_down(plan->children[1], top_ungrouped_agg != nullptr, right_delim_bindings) ||
         right_delim_bindings.size() != outer_descs.size())) {
        plan->children[1] = std::move(saved_rhs);
        dependent_join->conditions = std::move(saved_conds);
        next_table_index_ = saved_flatten_next_ti;
        out_zero_counts.clear();
        out_empty_fallbacks.clear();
        return false;
    }

    if (originally_ungrouped && !fallback_top_proj_entries.empty()) {
        LogicalProjection* top_proj = top_proj_chain.front();
        const ColumnBinding marker_binding{
            top_proj->table_index, ProjectionIndex{top_proj->expressions.size()}};
        top_proj->expressions.push_back(
            std::make_unique<BoundConstantExpression>(core::Value::Integer(1)));
        top_proj->output_names.push_back("__yaap_empty_agg_marker");
        for (auto& entry : fallback_top_proj_entries) {
            out_empty_fallbacks[{top_proj->table_index.index, entry.first}] = EmptyGroupFallback{
                marker_binding.table_index.index,
                marker_binding.column_index.index,
                std::move(entry.second)};
        }
    }

    if (originally_ungrouped && dependent_join->join_type == JOIN_INNER) {
        dependent_join->join_type = JOIN_LEFT;
    }

    dependent_join->correlated_columns.clear();
    dependent_join->correlated_columns.reserve(outer_descs.size());
    dependent_join->conditions.clear();
    dependent_join->conditions.reserve(outer_descs.size());
    for (size_t i = 0; i < outer_descs.size(); ++i) {
        dependent_join->correlated_columns.push_back(outer_descs[i].binding);
        auto lref = std::make_unique<BoundColumnRefExpression>(
            outer_descs[i].binding, "outer", outer_descs[i].name, outer_descs[i].type);
        auto rref = std::make_unique<BoundColumnRefExpression>(
            right_delim_bindings[i], "delim", outer_descs[i].name, outer_descs[i].type);
        dependent_join->conditions.push_back(
            MakeBoundComparison("=", std::move(lref), std::move(rref)));
    }
    dependent_join->correlation_mode = CorrelationMode::DELIM;
    dependent_join->null_keys_match = true;

    if (!post_inner_filters.empty()) {
        auto outer_filter = std::make_unique<LogicalFilter>();
        outer_filter->estimated_cardinality = plan->estimated_cardinality;
        outer_filter->expressions = std::move(post_inner_filters);
        outer_filter->children.push_back(std::move(plan));
        plan = std::move(outer_filter);
    }
    return true;
}

} // namespace yaap
