#include "optimizer/rules/optimizer_stats.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <sstream>

namespace yaap {

namespace {

std::atomic<const StatsProvider *> g_stats_provider{nullptr};
thread_local const StatsProvider *tl_scoped_stats_provider = nullptr;

size_t ClampCardinality(double value, size_t upper_bound) {
    if (value <= 0.0) {
        return 0;
    }
    constexpr double kMaxCardinality = 1e15;
    if (!std::isfinite(value) || value >= kMaxCardinality) {
        return upper_bound != 0 ? upper_bound : static_cast<size_t>(1000000000000000ULL);
    }
    auto rounded = static_cast<size_t>(std::ceil(value));
    if (upper_bound != 0) {
        rounded = std::min(rounded, upper_bound);
    }
    return std::max<size_t>(rounded, 1);
}

void MergeColumnStats(RelationStats& target, const RelationStats& source) {
    target.column_distinct_count.insert(target.column_distinct_count.end(),
                                        source.column_distinct_count.begin(),
                                        source.column_distinct_count.end());
    target.column_names.insert(target.column_names.end(), source.column_names.begin(), source.column_names.end());
    for (const auto& entry : source.column_stats) {
        target.column_stats[entry.first] = entry.second;
    }
    for (const auto& entry : source.aggregate_output_stats) {
        target.aggregate_output_stats[entry.first] = entry.second;
    }
    for (const auto& entry : source.equiv_parent) {
        RelationStatisticsHelper::UnionEquiv(target, entry.first, entry.second);
    }
}

bool IsComparisonOperator(const std::string& op_name) {
    return op_name == "=" || op_name == ">" || op_name == ">=" || op_name == "<" || op_name == "<=";
}

Expression* UnwrapStatsCastExpression(Expression* expr);

bool IsDynamicComparison(Expression* expression) {
    if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }

    auto* function = static_cast<BoundFunctionExpression*>(expression);
    if (!IsComparisonOperator(function->function_name) || function->children.size() != 2) {
        return false;
    }

    auto* left = UnwrapStatsCastExpression(function->children[0].get());
    auto* right = UnwrapStatsCastExpression(function->children[1].get());
    return left && right &&
           left->type != ExpressionType::BOUND_CONSTANT &&
           right->type != ExpressionType::BOUND_CONSTANT;
}

bool IsArrayMembershipPredicate(Expression* expression) {
    if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }

    auto* function = static_cast<BoundFunctionExpression*>(expression);
    return (function->function_name == "any" || function->function_name == "all") &&
           !function->children.empty();
}

bool ParseNumericConstant(const BoundConstantExpression* constant, double& value) {
    if (!constant || constant->IsNull()) {
        return false;
    }
    if (constant->val.HasFloat64()) {
        value = constant->val.GetFloat64();
        return true;
    }
    if (constant->val.HasInt64()) {
        value = static_cast<double>(constant->val.GetInt64());
        return true;
    }

    char* end = nullptr;
    const char* text = constant->Text().c_str();
    value = std::strtod(text, &end);
    if (end == text || (end && *end != '\0')) {
        return false;
    }
    return true;
}

bool ParseLimitValue(const BoundConstantExpression* constant, size_t& value) {
    double parsed = 0.0;
    if (!ParseNumericConstant(constant, parsed)) {
        return false;
    }
    if (parsed < 0.0) {
        value = 0;
        return true;
    }
    value = static_cast<size_t>(std::floor(parsed));
    return true;
}

bool IsLimitCoercionFunction(const std::string& function_name) {
    return function_name == "int8" || function_name == "int4" || function_name == "int2" ||
           function_name == "numeric" || function_name == "float8" || function_name == "float4";
}

bool TryParseLimitExpression(Expression* expression, size_t& value) {
    if (!expression) {
        return false;
    }

    if (expression->type == ExpressionType::BOUND_CONSTANT) {
        return ParseLimitValue(static_cast<BoundConstantExpression*>(expression), value);
    }

    if (expression->type == ExpressionType::BOUND_CAST) {
        auto* cast = static_cast<BoundCastExpression*>(expression);
        if (cast->return_type.IsNumericOrInt() || cast->return_type.IsFloatingPoint()) {
            return TryParseLimitExpression(cast->child.get(), value);
        }
    }

    if (expression->type == ExpressionType::BOUND_FUNCTION) {
        auto* function = static_cast<BoundFunctionExpression*>(expression);
        if (function->children.size() == 1 && IsLimitCoercionFunction(function->function_name)) {
            return TryParseLimitExpression(function->children[0].get(), value);
        }
    }

    return false;
}

bool IsStatsCastFunctionName(const std::string& function_name) {
    return function_name == "timestamp" || function_name == "date" ||
           function_name == "numeric" || function_name == "int8" ||
           function_name == "int4" || function_name == "int2" ||
           function_name == "bpchar" || function_name == "text" ||
           function_name == "varchar";
}

Expression* UnwrapStatsCastExpression(Expression* expr) {
    while (expr) {
        if (expr->type == ExpressionType::BOUND_CAST) {
            expr = static_cast<BoundCastExpression*>(expr)->child.get();
            continue;
        }
        if (expr->type == ExpressionType::BOUND_FUNCTION) {
            auto* func = static_cast<BoundFunctionExpression*>(expr);
            if (func->children.size() == 1 && IsStatsCastFunctionName(func->function_name)) {
                expr = func->children[0].get();
                continue;
            }
        }
        break;
    }
    return expr;
}

std::string DistinctExpressionKey(Expression* expression) {
    return expression ? ("h:" + std::to_string(expression->Hash())) : "<null>";
}

void CapColumnDistinctCounts(RelationStats& stats) {
    const size_t card_cap = std::max<size_t>(1, stats.cardinality);
    for (auto& entry : stats.column_stats) {
        if (entry.second.distinct.distinct_count > card_cap) {
            entry.second.distinct.distinct_count = card_cap;
        }
    }
    for (auto& d : stats.column_distinct_count) {
        if (d.distinct_count > card_cap) {
            d.distinct_count = card_cap;
        }
    }
}

bool IsEqualityConditionExpr(const Expression* expression) {
    if (!expression) {
        return false;
    }
    if (expression->type == ExpressionType::BOUND_FUNCTION) {
        const auto* fn = static_cast<const BoundFunctionExpression*>(expression);
        return fn->function_name == "=" && fn->children.size() == 2;
    }
    if (expression->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expression);
        if (conj->conjunction_kind != ConjunctionKind::AND) {
            return false;
        }
        for (const auto& child : conj->children) {
            if (IsEqualityConditionExpr(child.get())) {
                return true;
            }
        }
    }
    return false;
}

} // namespace

void
RegisterOptimizerStatsProvider(const StatsProvider *provider) noexcept
{
    g_stats_provider.store(provider, std::memory_order_release);
}

const StatsProvider *
GetOptimizerStatsProvider() noexcept
{
    if (tl_scoped_stats_provider != nullptr) {
        return tl_scoped_stats_provider;
    }
    return g_stats_provider.load(std::memory_order_acquire);
}

ScopedOptimizerStatsProvider::ScopedOptimizerStatsProvider(const StatsProvider *provider) noexcept
{
    if (provider != nullptr) {
        prev_ = tl_scoped_stats_provider;
        tl_scoped_stats_provider = provider;
        active_ = true;
    }
}

ScopedOptimizerStatsProvider::~ScopedOptimizerStatsProvider()
{
    if (active_) {
        tl_scoped_stats_provider = prev_;
    }
}

ColumnBindingKey MakeColumnBindingKey(ColumnBinding binding) {
    return ColumnBindingKey{binding.table_index.index, binding.column_index.index};
}

ColumnBindingKey FindEquivRep(const std::map<ColumnBindingKey, ColumnBindingKey>& parent, ColumnBindingKey key) {
    ColumnBindingKey cur = key;
    for (int hops = 0; hops < 64; ++hops) {
        auto it = parent.find(cur);
        if (it == parent.end() || it->second == cur) {
            return cur;
        }
        cur = it->second;
    }
    return cur;
}

bool UnionEquiv(std::map<ColumnBindingKey, ColumnBindingKey>& parent, ColumnBindingKey a, ColumnBindingKey b) {
    ColumnBindingKey ra = FindEquivRep(parent, a);
    ColumnBindingKey rb = FindEquivRep(parent, b);
    if (ra == rb) {
        return false;
    }
    if (rb < ra) {
        parent[ra] = rb;
        parent.emplace(rb, rb);
    } else {
        parent[rb] = ra;
        parent.emplace(ra, ra);
    }
    return true;
}

void RelationStatisticsHelper::RegisterCTEStats(size_t cte_index,
                                                RelationStats stats,
                                                std::vector<ColumnBinding> output_bindings) const {
    CapColumnDistinctCounts(stats);
    cte_stats_[cte_index] = CteStatsEntry{std::move(stats), std::move(output_bindings)};
}

void RelationStatisticsHelper::UnregisterCTEStats(size_t cte_index) const {
    cte_stats_.erase(cte_index);
}

RelationStats RelationStatisticsHelper::Extract(LogicalOperator& op) const {
    switch (op.type) {
        case LogicalOperatorType::LOGICAL_GET:
            return ExtractGetStats(static_cast<LogicalGet&>(op));
        case LogicalOperatorType::LOGICAL_DUMMY: {
            RelationStats stats;
            stats.cardinality = 1;
            stats.stats_initialized = true;
            stats.table_name = "dummy";
            return stats;
        }
        case LogicalOperatorType::LOGICAL_VALUES: {
            const auto& values = static_cast<const LogicalValues&>(op);
            RelationStats stats;
            stats.cardinality = values.rows.size();
            stats.stats_initialized = true;
            stats.table_name = "values";
            return stats;
        }
        case LogicalOperatorType::LOGICAL_DELIM_GET:
            return ExtractDelimGetStats(static_cast<LogicalDelimGet&>(op));
        case LogicalOperatorType::LOGICAL_PROJECTION:
            return ExtractProjectionStats(static_cast<LogicalProjection&>(op));
        case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
            return ExtractAggregateStats(static_cast<LogicalAggregate&>(op));
        case LogicalOperatorType::LOGICAL_FILTER:
            return ExtractFilterStats(static_cast<LogicalFilter&>(op));
        case LogicalOperatorType::LOGICAL_DISTINCT:
            return ExtractDistinctStats(static_cast<LogicalDistinct&>(op));
        case LogicalOperatorType::LOGICAL_SET_OPERATION: {
            RelationStats stats = ExtractUnaryStats(op);
            stats.cardinality = op.estimated_cardinality;
            return stats;
        }
        case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE: {
            if (op.children.size() == 2 && op.children[0] && op.children[1]) {
                auto& cte = static_cast<LogicalMaterializedCTE&>(op);
                RelationStats producer_stats = Extract(*op.children[0]);
                auto prev_it = cte_stats_.find(cte.table_index.index);
                bool had_prev = (prev_it != cte_stats_.end());
                CteStatsEntry prev_entry;
                if (had_prev) {
                    prev_entry = std::move(prev_it->second);
                }
                RegisterCTEStats(cte.table_index.index, std::move(producer_stats), cte.output_bindings);
                RelationStats consumer_stats = Extract(*op.children[1]);
                if (had_prev) {
                    cte_stats_[cte.table_index.index] = std::move(prev_entry);
                } else {
                    cte_stats_.erase(cte.table_index.index);
                }
                return consumer_stats;
            }
            if (op.children.size() == 2 && op.children[1]) {
                return Extract(*op.children[1]);
            }
            RelationStats stats;
            stats.cardinality = op.estimated_cardinality;
            return stats;
        }
        case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
            if (op.children.size() == 3 && op.children[0] && op.children[2]) {
                auto& rec = static_cast<LogicalRecursiveCTE&>(op);
                RelationStats producer_stats = Extract(*op.children[0]);
                producer_stats.cardinality = std::max<size_t>(1, producer_stats.cardinality * 4);
                auto prev_it = cte_stats_.find(rec.table_index.index);
                bool had_prev = (prev_it != cte_stats_.end());
                CteStatsEntry prev_entry;
                if (had_prev) {
                    prev_entry = std::move(prev_it->second);
                }
                RegisterCTEStats(rec.table_index.index, std::move(producer_stats), rec.output_bindings);
                RelationStats consumer_stats = Extract(*op.children[2]);
                if (had_prev) {
                    cte_stats_[rec.table_index.index] = std::move(prev_entry);
                } else {
                    cte_stats_.erase(rec.table_index.index);
                }
                return consumer_stats;
            }
            if (op.children.size() == 3 && op.children[2]) {
                return Extract(*op.children[2]);
            }
            RelationStats stats;
            stats.cardinality = op.estimated_cardinality;
            return stats;
        }
        case LogicalOperatorType::LOGICAL_CTE_REF:
            return ExtractCTERefStats(static_cast<LogicalCTERef&>(op));
        case LogicalOperatorType::LOGICAL_LIMIT:
            return ExtractLimitStats(static_cast<LogicalLimit&>(op));
        case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
            return ExtractJoinStats(op);
        default:
            return ExtractUnaryStats(op);
    }
}

RelationStats RelationStatisticsHelper::ExtractCTERefStats(LogicalCTERef& cte_ref) const {
    RelationStats stats;
    stats.cardinality = cte_ref.estimated_cardinality;
    auto it = cte_stats_.find(cte_ref.cte_index.index);
    if (it == cte_stats_.end()) {
        return stats;
    }

    const CteStatsEntry& entry = it->second;
    stats.stats_initialized = entry.stats.stats_initialized;
    if (entry.stats.cardinality > 0) {
        stats.cardinality = cte_ref.estimated_cardinality > 0
            ? std::min(cte_ref.estimated_cardinality, entry.stats.cardinality)
            : entry.stats.cardinality;
    } else {
        stats.cardinality = cte_ref.estimated_cardinality;
    }
    stats.table_name = !cte_ref.cte_name.empty() ? cte_ref.cte_name : entry.stats.table_name;

    for (size_t idx = 0; idx < entry.output_bindings.size(); ++idx) {
        const ColumnBinding& src_binding = entry.output_bindings[idx];
        ColumnStats col = LookupColumnStats(entry.stats, src_binding);
        ColumnBinding dst_binding{cte_ref.table_index, ProjectionIndex{idx}};
        if (col.has_stats) {
            col.binding = dst_binding;
            if (idx < cte_ref.output_names.size() && !cte_ref.output_names[idx].empty()) {
                col.column_name = cte_ref.output_names[idx];
            }
            stats.column_distinct_count.push_back(col.distinct);
            stats.column_names.push_back(col.column_name);
            stats.column_stats[MakeColumnBindingKey(dst_binding)] = col;
        }
        auto agg_it = entry.stats.aggregate_output_stats.find(MakeColumnBindingKey(src_binding));
        if (agg_it != entry.stats.aggregate_output_stats.end()) {
            stats.aggregate_output_stats[MakeColumnBindingKey(dst_binding)] = agg_it->second;
        }
    }
    CapColumnDistinctCounts(stats);
    return stats;
}

RelationStats RelationStatisticsHelper::ExtractGetStats(LogicalGet& get) const {
    RelationStats stats;
    stats.stats_initialized = true;
    stats.table_name = get.table_name;
    stats.cardinality = get.estimated_cardinality;

    auto apply_tablesample_stats = [&](RelationStats &target) {
        if (get.tablesample.method != TableSampleMethod::NONE) {
            if (get.tablesample.sample_percent <= 0.0) {
                target.cardinality = 0;
            } else {
                target.cardinality = std::max<size_t>(
                    1,
                    static_cast<size_t>(std::llround(
                        static_cast<double>(target.cardinality) * (get.tablesample.sample_percent / 100.0))));
            }
        }
    };

    const StatsProvider *provider = (provider_ != nullptr) ? provider_ : GetOptimizerStatsProvider();
    if (provider != nullptr && provider->PopulateGetStats(get, stats)) {
        apply_tablesample_stats(stats);
        const size_t base_cardinality = stats.cardinality;
        if (!get.filters.empty()) {
            stats.cardinality = EstimateFilterCardinality(stats, get.filters);
            stats.filter_strength = base_cardinality > 0
                ? std::clamp(static_cast<double>(stats.cardinality) / static_cast<double>(base_cardinality), 0.0, 1.0)
                : 1.0;
        }
        return stats;
    }

    apply_tablesample_stats(stats);

    for (size_t idx = 0; idx < get.output_names.size(); ++idx) {
        ColumnStats col;
        col.binding = ColumnBinding{get.table_index, ProjectionIndex{idx}};
        col.base_cardinality = stats.cardinality;
        col.base_table_index = get.table_index.index;
        col.has_stats = true;
        col.table_name = get.table_name;
        col.column_name = get.output_names[idx];
        col.distinct.distinct_count = std::max<size_t>(1, stats.cardinality == 0 ? 1 : stats.cardinality);
        col.base_distinct_count = col.distinct.distinct_count;
        stats.column_distinct_count.push_back(col.distinct);
        stats.column_names.push_back(col.column_name);
        stats.column_stats[MakeColumnBindingKey(col.binding)] = std::move(col);
    }

    if (!get.filters.empty()) {
        const size_t base_cardinality = stats.cardinality;
        stats.cardinality = EstimateFilterCardinality(stats, get.filters);
        stats.filter_strength = base_cardinality > 0
            ? std::clamp(static_cast<double>(stats.cardinality) / static_cast<double>(base_cardinality), 0.0, 1.0)
            : 1.0;
        CapColumnDistinctCounts(stats);
    }

    return stats;
}

RelationStats RelationStatisticsHelper::ExtractProjectionStats(LogicalProjection& projection) const {
    RelationStats input_stats = Extract(*projection.children[0]);
    RelationStats stats;
    stats.cardinality = projection.estimated_cardinality;
    stats.stats_initialized = input_stats.stats_initialized;
    stats.table_name = input_stats.table_name;

    for (size_t idx = 0; idx < projection.expressions.size(); ++idx) {
        const auto& expression = projection.expressions[idx];
        std::vector<ColumnBinding> bindings;
        CollectColumnRefs(expression.get(), bindings);
        if (bindings.size() == 1) {
            auto column = LookupColumnStats(input_stats, bindings[0]);
            if (column.has_stats) {
                ColumnBinding output_binding{projection.table_index, ProjectionIndex{idx}};
                column.binding = output_binding;
                column.column_name = idx < projection.output_names.size()
                    ? projection.output_names[idx]
                    : column.column_name;
                stats.column_distinct_count.push_back(column.distinct);
                stats.column_names.push_back(column.column_name);
                stats.column_stats[MakeColumnBindingKey(output_binding)] = column;
            }
        }
    }

    return stats;
}

RelationStats RelationStatisticsHelper::ExtractAggregateStats(LogicalAggregate& aggregate) const {
    RelationStats input_stats = Extract(*aggregate.children[0]);
    RelationStats stats;
    stats.cardinality = aggregate.estimated_cardinality;
    stats.stats_initialized = input_stats.stats_initialized;
    stats.table_name = input_stats.table_name;
    const size_t input_cardinality = input_stats.cardinality;

    for (size_t i = 0; i < aggregate.groups.size(); ++i) {
        const auto& group = aggregate.groups[i];
        std::vector<ColumnBinding> bindings;
        CollectColumnRefs(group.get(), bindings);
        if (bindings.size() == 1) {
            auto column = LookupColumnStats(input_stats, bindings[0]);
            if (column.has_stats) {
                ColumnBinding output_binding{aggregate.group_index, ProjectionIndex{i}};
                column.binding = output_binding;
                stats.column_distinct_count.push_back(column.distinct);
                stats.column_names.push_back(column.column_name);
                stats.column_stats[MakeColumnBindingKey(output_binding)] = column;
            }
        }
    }

    for (size_t i = 0; i < aggregate.expressions.size(); ++i) {
        auto* expression = aggregate.expressions[i].get();
        if (!expression || expression->type != ExpressionType::BOUND_AGGREGATE) {
            continue;
        }

        auto* agg_expr = static_cast<BoundAggregateExpression*>(expression);
        ColumnBinding binding{aggregate.aggregate_index, ProjectionIndex{i}};
        ColumnStats column;
        column.binding = binding;
        column.base_cardinality = stats.cardinality;
        column.has_stats = true;
        column.table_name = "agg";
        column.column_name = i < aggregate.aggregate_names.size()
            ? aggregate.aggregate_names[i]
            : agg_expr->function_name;
        column.distinct.distinct_count = std::max<size_t>(1, stats.cardinality == 0 ? 1 : stats.cardinality);
        stats.column_distinct_count.push_back(column.distinct);
        stats.column_names.push_back(column.column_name);
        stats.column_stats[MakeColumnBindingKey(binding)] = column;

        AggregateOutputStats output_stats;
        output_stats.has_stats = true;
        output_stats.is_count_like = agg_expr->function_name == "count";
        output_stats.is_count_star = output_stats.is_count_like && agg_expr->children.empty();
        output_stats.is_count_distinct = output_stats.is_count_like && agg_expr->is_distinct;
        output_stats.input_cardinality = input_cardinality;
        output_stats.group_cardinality = stats.cardinality;
        output_stats.effective_input_cardinality = input_cardinality;
        if (output_stats.is_count_distinct) {
            output_stats.effective_input_cardinality = EstimateDistinctCardinality(input_stats, agg_expr->children);
        } else if (output_stats.is_count_like && !agg_expr->children.empty()) {
            size_t effective = input_cardinality;
            for (const auto& child : agg_expr->children) {
                std::vector<ColumnBinding> bindings;
                CollectColumnRefs(child.get(), bindings);
                if (bindings.size() == 1) {
                    auto child_column = LookupColumnStats(input_stats, bindings[0]);
                    if (child_column.has_stats) {
                        double non_null = static_cast<double>(effective) * (1.0 - child_column.null_fraction);
                        effective = ClampCardinality(non_null, input_cardinality);
                    }
                }
            }
            output_stats.effective_input_cardinality = effective;
        }
        stats.aggregate_output_stats[MakeColumnBindingKey(binding)] = output_stats;
    }

    return stats;
}

RelationStats RelationStatisticsHelper::ExtractDistinctStats(LogicalDistinct& distinct) const {
    RelationStats input_stats = Extract(*distinct.children[0]);
    RelationStats stats = input_stats;
    stats.cardinality = EstimateDistinctCardinality(input_stats, distinct.expressions);
    return stats;
}

RelationStats RelationStatisticsHelper::ExtractFilterStats(LogicalFilter& filter) const {
    RelationStats input_stats = Extract(*filter.children[0]);
    RelationStats stats = input_stats;
    stats.cardinality = EstimateFilterCardinality(input_stats, filter.expressions);
    if (input_stats.cardinality > 0) {
        stats.filter_strength *= static_cast<double>(stats.cardinality) /
            static_cast<double>(input_stats.cardinality);
    }
    CapColumnDistinctCounts(stats);
    return stats;
}

RelationStats RelationStatisticsHelper::ExtractLimitStats(LogicalLimit& limit) const {
    RelationStats input_stats = Extract(*limit.children[0]);
    RelationStats stats = input_stats;
    stats.cardinality = EstimateLimitCardinality(input_stats, limit.limit_count.get(), limit.limit_offset.get());
    return stats;
}

RelationStats RelationStatisticsHelper::ExtractDelimGetStats(LogicalDelimGet& delim_get) const {
    RelationStats stats;
    stats.cardinality = std::max<size_t>(1, delim_get.estimated_cardinality);
    stats.stats_initialized = true;
    stats.table_name = "delim_get";

    for (size_t i = 0; i < delim_get.correlated_columns.size(); ++i) {
        ColumnBinding binding{delim_get.table_index, ProjectionIndex{i}};
        DistinctCount distinct{stats.cardinality, false};
        stats.column_distinct_count.push_back(distinct);
        std::string column_name = i < delim_get.output_names.size()
            ? delim_get.output_names[i]
            : "delim" + std::to_string(i + 1);
        stats.column_names.push_back(column_name);
        ColumnStats column;
        column.binding = binding;
        column.distinct = distinct;
        column.has_stats = true;
        column.table_name = "delim_get";
        column.column_name = column_name;
        stats.column_stats[MakeColumnBindingKey(binding)] = column;
    }

    return stats;
}

RelationStats RelationStatisticsHelper::ExtractUnaryStats(LogicalOperator& op) const {
    if (op.children.empty()) {
        RelationStats stats;
        stats.cardinality = op.estimated_cardinality;
        return stats;
    }

    RelationStats stats = Extract(*op.children[0]);
    stats.cardinality = op.estimated_cardinality;
    return stats;
}

RelationStats RelationStatisticsHelper::ExtractJoinStats(LogicalOperator& op) const {
    RelationStats stats;
    if (op.children.size() != 2) {
        stats.cardinality = op.estimated_cardinality;
        return stats;
    }

    auto left_stats = Extract(*op.children[0]);
    auto right_stats = Extract(*op.children[1]);
    stats = CombineReorderableStats(left_stats, right_stats, op.estimated_cardinality);

    if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
        op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
        op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
        auto& join = static_cast<LogicalComparisonJoin&>(op);
        for (const auto& condition : join.conditions) {
            ColumnBinding left_binding;
            ColumnBinding right_binding;
            if (!TryExtractEqualityColumns(condition.get(), left_binding, right_binding)) {
                continue;
            }
            if (!join.dependent && join.join_type == JOIN_INNER) {
                ::yaap::UnionEquiv(stats.equiv_parent,
                                   MakeColumnBindingKey(left_binding),
                                   MakeColumnBindingKey(right_binding));
            }

            auto left_column = LookupColumnStats(stats, left_binding);
            auto right_column = LookupColumnStats(stats, right_binding);
            if (!left_column.has_stats || !right_column.has_stats ||
                left_column.distinct.distinct_count == 0 || right_column.distinct.distinct_count == 0) {
                continue;
            }

            auto unified_distinct = std::max<size_t>(
                1,
                std::min({left_column.distinct.distinct_count,
                          right_column.distinct.distinct_count,
                          std::max<size_t>(1, stats.cardinality)}));
            left_column.distinct.distinct_count = unified_distinct;
            right_column.distinct.distinct_count = unified_distinct;
            if (left_column.base_distinct_count > 0 && right_column.base_distinct_count > 0) {
                const size_t unified_base = std::min(left_column.base_distinct_count, right_column.base_distinct_count);
                left_column.base_distinct_count = unified_base;
                right_column.base_distinct_count = unified_base;
            }
            stats.column_stats[MakeColumnBindingKey(left_binding)] = left_column;
            stats.column_stats[MakeColumnBindingKey(right_binding)] = right_column;
        }
    }

    return stats;
}

size_t RelationStatisticsHelper::EstimateFilterCardinality(
    const RelationStats& input_stats,
    const std::vector<std::unique_ptr<Expression>>& filters) const {
    size_t cardinality = input_stats.cardinality;
    std::map<ColumnBindingKey, std::vector<ColumnFilterConstraint>> grouped_constraints;
    std::set<ColumnBindingKey> equality_filtered_cols;
    for (const auto& filter : filters) {
        ColumnBinding binding;
        BoundConstantExpression* constant = nullptr;
        std::string op_name;
        if (TryExtractColumnConstantComparison(filter.get(), binding, constant, op_name) &&
            constant != nullptr && !constant->IsNull()) {
            ColumnBindingKey col_key = MakeColumnBindingKey(binding);
            grouped_constraints[col_key].push_back({constant, op_name, filter.get()});
            if (op_name == "=") {
                equality_filtered_cols.insert(col_key);
            }
        }
    }

    std::set<Expression*> handled_filters;
    for (const auto& entry : grouped_constraints) {
        if (entry.second.size() < 2) {
            continue;
        }
        ColumnBinding binding{TableIndex{entry.first.table_index}, ProjectionIndex{entry.first.column_index}};
        auto column_stats = LookupColumnStats(input_stats, binding);
        if (!column_stats.has_stats) {
            continue;
        }
        const StatsProvider *provider = (provider_ != nullptr) ? provider_ : GetOptimizerStatsProvider();
        double selectivity = (provider != nullptr && column_stats.has_catalog_stats)
            ? provider->EstimateCombinedSelectivity(column_stats, entry.second)
            : -1.0;
        if (selectivity < 0.0) {
            continue;
        }
        cardinality = ClampCardinality(static_cast<double>(cardinality) * selectivity, input_stats.cardinality);
        for (const auto& constraint : entry.second) {
            handled_filters.insert(constraint.expression);
        }
    }

    (void)equality_filtered_cols;

    for (const auto& filter : filters) {
        if (handled_filters.find(filter.get()) != handled_filters.end()) {
            continue;
        }
        if (filter && filter->type == ExpressionType::BOUND_CONJUNCTION) {
            const auto* conj = static_cast<const BoundConjunctionExpression*>(filter.get());
            if (conj->conjunction_kind == ConjunctionKind::OR && !conj->children.empty()) {
                ColumnBinding common_binding{};
                bool has_common = false;
                bool all_same_col_eq = true;
                std::vector<BoundConstantExpression*> constants;
                constants.reserve(conj->children.size());
                for (const auto& ch : conj->children) {
                    ColumnBinding b;
                    BoundConstantExpression* c = nullptr;
                    std::string op;
                    if (!TryExtractColumnConstantComparison(ch.get(), b, c, op) ||
                        c == nullptr || c->IsNull() || op != "=") {
                        all_same_col_eq = false;
                        break;
                    }
                    if (!has_common) {
                        common_binding = b;
                        has_common = true;
                    } else if (common_binding.table_index.index != b.table_index.index ||
                               common_binding.column_index.index != b.column_index.index) {
                        all_same_col_eq = false;
                        break;
                    }
                    constants.push_back(c);
                }
                if (all_same_col_eq && has_common) {
                    const ColumnBindingKey key = MakeColumnBindingKey(common_binding);
                    auto same_constant = [](const BoundConstantExpression* a,
                                            const BoundConstantExpression* b) -> bool {
                        if (!a || !b || a->IsNull() || b->IsNull()) {
                            return false;
                        }
                        if (a->val.HasInt64() && b->val.HasInt64()) {
                            return a->val.GetInt64() == b->val.GetInt64();
                        }
                        return a->Text() == b->Text();
                    };
                    bool subsumed_by_eq = false;
                    auto git = grouped_constraints.find(key);
                    if (git != grouped_constraints.end()) {
                        for (const auto& existing : git->second) {
                            if (existing.op_name != "=") {
                                continue;
                            }
                            for (const auto* oc : constants) {
                                if (same_constant(existing.constant, oc)) {
                                    subsumed_by_eq = true;
                                    break;
                                }
                            }
                            if (subsumed_by_eq) {
                                break;
                            }
                        }
                    }
                    if (subsumed_by_eq) {
                        continue;
                    }
                    const auto column_stats = LookupColumnStats(input_stats, common_binding);
                    const StatsProvider* provider = (provider_ != nullptr) ? provider_ : GetOptimizerStatsProvider();
                    double total_sel = 0.0;
                    for (const auto* oc : constants) {
                        double sel = -1.0;
                        if (provider != nullptr && column_stats.has_stats && column_stats.has_catalog_stats) {
                            sel = provider->EstimateComparisonSelectivity(column_stats, oc, "=");
                        }
                        if (sel < 0.0) {
                            if (column_stats.has_stats && column_stats.distinct.distinct_count > 0) {
                                sel = 1.0 / static_cast<double>(column_stats.distinct.distinct_count);
                            } else {
                                sel = DEFAULT_SELECTIVITY;
                            }
                        }
                        total_sel += std::clamp(sel, 1e-6, 1.0);
                    }
                    total_sel = std::clamp(total_sel, 1e-6, 1.0);
                    cardinality = ClampCardinality(
                        static_cast<double>(cardinality) * total_sel,
                        input_stats.cardinality);
                    continue;
                }
            }
        }
        cardinality = EstimateSingleFilter(cardinality, input_stats, filter.get());
    }
    return cardinality;
}

size_t RelationStatisticsHelper::EstimateDistinctCardinality(
    const RelationStats& input_stats,
    const std::vector<std::unique_ptr<Expression>>& distincts) const {
    if (input_stats.cardinality == 0) {
        return 0;
    }
    if (distincts.empty()) {
        return input_stats.cardinality;
    }

    double cardinality = 1.0;
    bool used_stats = false;
    std::set<std::string> seen_expressions;
    for (const auto& distinct : distincts) {
        auto key = DistinctExpressionKey(distinct.get());
        if (!seen_expressions.insert(key).second) {
            continue;
        }

        if (distinct && distinct->type == ExpressionType::BOUND_CONSTANT) {
            cardinality *= 1.0;
            used_stats = true;
            continue;
        }

        std::vector<ColumnBinding> bindings;
        CollectColumnRefs(distinct.get(), bindings);
        std::set<ColumnBindingKey> unique_bindings;
        for (const auto& binding : bindings) {
            unique_bindings.insert(MakeColumnBindingKey(binding));
        }

        if (!unique_bindings.empty()) {
            double expr_cardinality = 1.0;
            bool expr_used_stats = false;
            for (const auto& binding_key : unique_bindings) {
                ColumnBinding binding{TableIndex{binding_key.table_index}, ProjectionIndex{binding_key.column_index}};
                auto column = LookupColumnStats(input_stats, binding);
                if (column.has_stats && column.distinct.distinct_count > 0) {
                    expr_cardinality *= static_cast<double>(column.distinct.distinct_count);
                    expr_used_stats = true;
                } else {
                    expr_cardinality *= std::max<double>(1.0, static_cast<double>(input_stats.cardinality) * 0.5);
                }
            }
            cardinality *= expr_cardinality;
            used_stats = used_stats || expr_used_stats;
            continue;
        }

        cardinality *= std::max<double>(1.0, static_cast<double>(input_stats.cardinality) * 0.5);
    }

    if (!used_stats) {
        cardinality = static_cast<double>(input_stats.cardinality) * 0.5;
    }

    return ClampCardinality(cardinality, input_stats.cardinality);
}

size_t RelationStatisticsHelper::EstimateLimitCardinality(const RelationStats& input_stats,
                                                          Expression* limit_count,
                                                          Expression* limit_offset) const {
    size_t count = input_stats.cardinality;
    size_t offset = 0;

    if (TryParseLimitExpression(limit_count, count)) {
        count = std::min(count, input_stats.cardinality);
    }

    if (TryParseLimitExpression(limit_offset, offset)) {
        // Parsed successfully.
    }

    if (offset >= input_stats.cardinality) {
        return 0;
    }

    size_t remaining = input_stats.cardinality - offset;
    return std::min(count, remaining);
}

size_t RelationStatisticsHelper::EstimateSingleFilter(size_t input_cardinality,
                                                      const RelationStats& input_stats,
                                                      Expression* filter) const {
    if (input_cardinality == 0) {
        return 0;
    }

    ColumnBinding binding;
    BoundConstantExpression* constant = nullptr;
    std::string op_name;
    if (TryExtractColumnConstantComparison(filter, binding, constant, op_name)) {
        auto aggregate_output = input_stats.aggregate_output_stats.find(MakeColumnBindingKey(binding));
        if (aggregate_output != input_stats.aggregate_output_stats.end() &&
            aggregate_output->second.has_stats &&
            aggregate_output->second.is_count_like) {
            double constant_value = 0.0;
            if (ParseNumericConstant(constant, constant_value)) {
                size_t estimated_cardinality = input_cardinality;
                if (EstimateCountFilter(aggregate_output->second, op_name, constant_value, estimated_cardinality)) {
                    return estimated_cardinality;
                }
            }
        }

        auto column_stats = LookupColumnStats(input_stats, binding);
        const StatsProvider *provider = (provider_ != nullptr) ? provider_ : GetOptimizerStatsProvider();
        if (provider != nullptr && column_stats.has_stats && column_stats.has_catalog_stats) {
            double selectivity = provider->EstimateComparisonSelectivity(column_stats, constant, op_name);
            if (selectivity >= 0.0) {
                return ClampCardinality(static_cast<double>(input_cardinality) * selectivity, input_cardinality);
            }
        }
    }

    if (IsDynamicComparison(filter) || IsArrayMembershipPredicate(filter)) {
        return input_cardinality;
    }

    return ClampCardinality(static_cast<double>(input_cardinality) * DEFAULT_SELECTIVITY, input_cardinality);
}

ColumnBindingKey RelationStatisticsHelper::FindEquivRoot(const RelationStats& stats,
                                                           ColumnBindingKey key) {
    ColumnBindingKey cur = key;
    const size_t max_steps = stats.equiv_parent.size();
    for (size_t step = 0; step <= max_steps; ++step) {
        auto it = stats.equiv_parent.find(cur);
        if (it == stats.equiv_parent.end()) {
            return cur;
        }
        if (it->second.table_index == cur.table_index &&
            it->second.column_index == cur.column_index) {
            return cur;
        }
        cur = it->second;
    }
    return cur;
}

void RelationStatisticsHelper::UnionEquiv(RelationStats& stats,
                                          ColumnBindingKey a,
                                          ColumnBindingKey b) {
    const ColumnBindingKey ra = FindEquivRoot(stats, a);
    const ColumnBindingKey rb = FindEquivRoot(stats, b);
    if (ra.table_index != rb.table_index || ra.column_index != rb.column_index) {
        stats.equiv_parent[rb] = ra;
    }
}

double RelationStatisticsHelper::EstimateKeyJoinDivisor(const ColumnStats& left_column,
                                                        const RelationStats& left_stats,
                                                        const ColumnStats& right_column,
                                                        const RelationStats& right_stats) {
    const size_t base_div_sz = std::max(left_column.distinct.distinct_count,
                                        right_column.distinct.distinct_count);
    const double base_div = static_cast<double>(std::max<size_t>(1, base_div_sz));
    if (left_column.distinct.distinct_count == 0 || right_column.distinct.distinct_count == 0 ||
        left_column.distinct.distinct_count == right_column.distinct.distinct_count) {
        return base_div;
    }

    const bool left_is_pk = left_column.distinct.distinct_count > right_column.distinct.distinct_count;
    const ColumnStats& pk_col = left_is_pk ? left_column : right_column;
    const ColumnStats& fk_col = left_is_pk ? right_column : left_column;
    const RelationStats& pk_stats = left_is_pk ? left_stats : right_stats;

    if (!pk_col.has_scalar_bounds || !fk_col.has_scalar_bounds) {
        return base_div;
    }
    const double pk_span = pk_col.scalar_max - pk_col.scalar_min;
    if (pk_span <= 0.0) {
        return base_div;
    }
    const double overlap_min = std::max(pk_col.scalar_min, fk_col.scalar_min);
    const double overlap_max = std::min(pk_col.scalar_max, fk_col.scalar_max);
    if (overlap_max < overlap_min) {
        return base_div;
    }
    const double overlap_frac = (overlap_max - overlap_min) / pk_span;
    if (overlap_frac >= 0.5) {
        return base_div;
    }
    const double scaled_pk = static_cast<double>(pk_col.distinct.distinct_count) * overlap_frac;
    const double fk_ndv = static_cast<double>(fk_col.distinct.distinct_count);
    const double pk_card = static_cast<double>(pk_stats.cardinality);
    const double effective = std::max({scaled_pk, fk_ndv, pk_card});
    return std::max(1.0, std::min(base_div, effective));
}

double RelationStatisticsHelper::EstimateCompositeJoinDivisor(const std::vector<JoinKeyStats>& keys,
                                                                size_t left_fallback_card,
                                                                size_t right_fallback_card) {
    if (keys.empty()) {
        return 1.0;
    }

    std::vector<double> key_ndvs;
    key_ndvs.reserve(keys.size());
    std::map<size_t, size_t> left_caps;
    std::map<size_t, size_t> right_caps;
    for (const auto& k : keys) {
        if (k.left_distinct == 0 || k.right_distinct == 0) {
            continue;
        }
        const double base_div = static_cast<double>(std::max(k.left_distinct, k.right_distinct));
        double div = k.effective_divisor > 0.0 ? k.effective_divisor : base_div;
        if (div >= base_div) {
            size_t eff_ndv = std::max(k.left_distinct, k.right_distinct);
            static constexpr size_t kPgAnalyzeSampleRows = 30000;
            if (k.left_base_distinct > 0 && k.right_base_distinct > 0) {
                const size_t min_base = std::min(k.left_base_distinct, k.right_base_distinct);
                const size_t max_base = std::max(k.left_base_distinct, k.right_base_distinct);
                /* PG's default ANALYZE sample (30,000 rows) severely underestimates high-NDV
                 * foreign keys (e.g. ss_customer_sk ~145K vs customer PK 2M).  Low-NDV
                 * columns (<= 30,000, e.g. 5-year fact sold_date_sk ~1,823 vs 200-year
                 * date_dim 73,049) are accurately measured inside the sample. */
                const size_t ref_base = (min_base > kPgAnalyzeSampleRows) ? max_base : min_base;
                eff_ndv = std::max(eff_ndv, ref_base);
            }
            if (k.right_base_distinct > k.right_distinct && eff_ndv == k.right_distinct) {
                const size_t max_scaled = static_cast<size_t>(std::ceil(
                    static_cast<double>(k.right_distinct) / DEFAULT_SELECTIVITY));
                eff_ndv = std::min(k.right_base_distinct, std::max(eff_ndv, max_scaled));
            } else if (k.left_base_distinct > k.left_distinct && eff_ndv == k.left_distinct) {
                const size_t max_scaled = static_cast<size_t>(std::ceil(
                    static_cast<double>(k.left_distinct) / DEFAULT_SELECTIVITY));
                eff_ndv = std::min(k.left_base_distinct, std::max(eff_ndv, max_scaled));
            }
            div = std::max(div, static_cast<double>(eff_ndv));
        }
        key_ndvs.push_back(std::max(1.0, div));
        if (k.left_base_cardinality > 0) {
            auto& cur = left_caps[k.left_table_index];
            cur = std::max(cur, k.left_base_cardinality);
        }
        if (k.right_base_cardinality > 0) {
            auto& cur = right_caps[k.right_table_index];
            cur = std::max(cur, k.right_base_cardinality);
        }
    }

    if (key_ndvs.empty()) {
        return 1.0;
    }
    if (key_ndvs.size() == 1) {
        return std::max(1.0, key_ndvs[0]);
    }

    std::sort(key_ndvs.begin(), key_ndvs.end(), std::greater<double>());
    double raw = std::max(1.0, key_ndvs[0]);
    double exponent = 0.5;
    for (size_t i = 1; i < key_ndvs.size(); ++i) {
        raw *= std::pow(std::max(1.0, key_ndvs[i]), exponent);
        exponent *= 0.5;
    }

    constexpr double kMaxCapProduct = 1e18;
    auto product_cap = [&](const std::map<size_t, size_t>& table_caps, size_t fallback) -> double {
        if (table_caps.empty()) {
            return static_cast<double>(fallback);
        }
        double prod = 1.0;
        for (const auto& entry : table_caps) {
            if (entry.second == 0) {
                continue;
            }
            const double val = static_cast<double>(entry.second);
            if (prod > kMaxCapProduct / val) {
                return kMaxCapProduct;
            }
            prod *= val;
        }
        return prod;
    };

    const double left_cap = product_cap(left_caps, left_fallback_card);
    const double right_cap = product_cap(right_caps, right_fallback_card);
    double cap = 0.0;
    if (left_cap > 0.0 && right_cap > 0.0) {
        cap = std::min(left_cap, right_cap);
    } else {
        cap = std::max(left_cap, right_cap);
    }
    if (cap <= 0.0) {
        return raw;
    }
    return std::max(key_ndvs[0], std::min(raw, cap));
}

size_t RelationStatisticsHelper::EstimateJoinCardinality(
    const RelationStats& left_stats,
    const RelationStats& right_stats,
    const std::vector<Expression*>& join_conditions) const {
    if (left_stats.cardinality == 0 || right_stats.cardinality == 0) {
        return 0;
    }

    double cardinality = static_cast<double>(left_stats.cardinality) * static_cast<double>(right_stats.cardinality);
    std::vector<JoinKeyStats> join_key_stats;
    auto cut_equiv = left_stats.equiv_parent;
    for (const auto& kv : right_stats.equiv_parent) {
        ::yaap::UnionEquiv(cut_equiv, kv.first, kv.second);
    }
    size_t non_equi_count = 0;

    for (auto* condition : join_conditions) {
        ColumnBinding left_binding;
        ColumnBinding right_binding;
        if (!TryExtractEqualityColumns(condition, left_binding, right_binding)) {
            if (!IsEqualityConditionExpr(condition)) {
                non_equi_count++;
            }
            continue;
        }

        auto actual_left_binding = left_binding;
        auto actual_right_binding = right_binding;
        auto left_column = LookupColumnStats(left_stats, actual_left_binding);
        auto right_column = LookupColumnStats(right_stats, actual_right_binding);
        if (!left_column.has_stats || !right_column.has_stats) {
            std::swap(actual_left_binding, actual_right_binding);
            left_column = LookupColumnStats(left_stats, actual_left_binding);
            right_column = LookupColumnStats(right_stats, actual_right_binding);
        }

        if (!::yaap::UnionEquiv(cut_equiv,
                                MakeColumnBindingKey(actual_left_binding),
                                MakeColumnBindingKey(actual_right_binding))) {
            continue;
        }

        if (left_column.has_stats && right_column.has_stats &&
            left_column.distinct.distinct_count > 0 && right_column.distinct.distinct_count > 0) {
            const double eff_div = EstimateKeyJoinDivisor(
                left_column, left_stats, right_column, right_stats);
            const size_t left_tid = left_column.base_table_index != SIZE_MAX
                ? left_column.base_table_index
                : actual_left_binding.table_index.index;
            const size_t right_tid = right_column.base_table_index != SIZE_MAX
                ? right_column.base_table_index
                : actual_right_binding.table_index.index;
            join_key_stats.push_back(JoinKeyStats{
                left_column.distinct.distinct_count,
                right_column.distinct.distinct_count,
                left_column.base_cardinality,
                right_column.base_cardinality,
                left_tid,
                right_tid,
                eff_div,
                left_column.base_distinct_count,
                right_column.base_distinct_count});
        }
    }

    if (!join_key_stats.empty()) {
        double divisor = EstimateCompositeJoinDivisor(
            join_key_stats, left_stats.cardinality, right_stats.cardinality);
        if (divisor > 1.0) {
            cardinality /= divisor;
        }
        for (size_t i = 0; i < non_equi_count; ++i) {
            cardinality *= DEFAULT_SELECTIVITY;
        }
    } else if (non_equi_count > 0) {
        for (size_t i = 0; i < non_equi_count; ++i) {
            cardinality *= DEFAULT_SELECTIVITY;
        }
    } else if (!join_conditions.empty()) {
        cardinality *= DEFAULT_SELECTIVITY;
    }

    return ClampCardinality(cardinality, 0);
}

size_t RelationStatisticsHelper::EstimateSemiOrAntiJoinCardinality(
    const RelationStats& left_stats,
    const RelationStats& right_stats,
    const std::vector<Expression*>& join_conditions,
    bool anti) const {
    if (left_stats.cardinality == 0) {
        return 0;
    }

    double matched_fraction = -1.0;
    bool used_stats = false;
    for (auto* condition : join_conditions) {
        ColumnBinding left_binding;
        ColumnBinding right_binding;
        if (!TryExtractEqualityColumns(condition, left_binding, right_binding)) {
            continue;
        }

        auto left_column = LookupColumnStats(left_stats, left_binding);
        auto right_column = LookupColumnStats(right_stats, right_binding);
        if (!left_column.has_stats || !right_column.has_stats) {
            left_column = LookupColumnStats(left_stats, right_binding);
            right_column = LookupColumnStats(right_stats, left_binding);
        }
        if (!left_column.has_stats || !right_column.has_stats ||
            left_column.distinct.distinct_count == 0 || right_column.distinct.distinct_count == 0) {
            continue;
        }

        /* Column NDV comes from the base relation and is kept in
         * base_distinct_count before post-filter capping. Scale it by the
         * filtered relation's selectivity before estimating key coverage;
         * otherwise a selective RHS (e.g. Q16's supplier comment predicate)
         * can appear to contain every key. */
        const size_t raw_right_ndv = right_column.base_distinct_count > 0
            ? right_column.base_distinct_count
            : right_column.distinct.distinct_count;
        const double filtered_right_ndv = std::min(
            static_cast<double>(right_stats.cardinality),
            static_cast<double>(raw_right_ndv) *
                std::max(0.0, std::min(1.0, right_stats.filter_strength)));
        double coverage = std::min(
            1.0,
            filtered_right_ndv /
                static_cast<double>(std::max<size_t>(1, left_column.distinct.distinct_count)));
        matched_fraction = used_stats ? matched_fraction * coverage : coverage;
        used_stats = true;
    }

    if (!used_stats) {
        if (join_conditions.empty()) {
            matched_fraction = DEFAULT_SELECTIVITY;
        } else {
            auto joined = EstimateJoinCardinality(left_stats, right_stats, join_conditions);
            matched_fraction = std::min(
                1.0,
                static_cast<double>(joined) / static_cast<double>(std::max<size_t>(1, left_stats.cardinality)));
        }
    }

    matched_fraction = std::max(0.0, std::min(1.0, matched_fraction));
    size_t matched_rows = ClampCardinality(
        matched_fraction * static_cast<double>(left_stats.cardinality),
        left_stats.cardinality);
    if (!anti) {
        return matched_rows;
    }
    return left_stats.cardinality > matched_rows ? left_stats.cardinality - matched_rows : 0;
}

RelationStats RelationStatisticsHelper::CombineReorderableStats(
    const RelationStats& left_stats,
    const RelationStats& right_stats,
    size_t cardinality) const {
    RelationStats stats;
    stats.cardinality = cardinality;
    stats.stats_initialized = left_stats.stats_initialized || right_stats.stats_initialized;
    MergeColumnStats(stats, left_stats);
    MergeColumnStats(stats, right_stats);
    for (const auto& kv : left_stats.equiv_parent) {
        ::yaap::UnionEquiv(stats.equiv_parent, kv.first, kv.second);
    }
    for (const auto& kv : right_stats.equiv_parent) {
        ::yaap::UnionEquiv(stats.equiv_parent, kv.first, kv.second);
    }
    if (cardinality > 0) {
        CapColumnDistinctCounts(stats);
    }
    return stats;
}

ColumnStats RelationStatisticsHelper::LookupColumnStats(const RelationStats& stats, ColumnBinding binding) const {
    auto entry = stats.column_stats.find(MakeColumnBindingKey(binding));
    if (entry == stats.column_stats.end()) {
        return ColumnStats{};
    }
    return entry->second;
}

bool RelationStatisticsHelper::TryExtractEqualityColumns(Expression* expression,
                                                        ColumnBinding& left,
                                                        ColumnBinding& right) const {
    if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }
    auto* function = static_cast<BoundFunctionExpression*>(expression);
    if (function->function_name != "=" || function->children.size() != 2) {
        return false;
    }
    auto* left_expr = UnwrapStatsCastExpression(function->children[0].get());
    auto* right_expr = UnwrapStatsCastExpression(function->children[1].get());
    if (!left_expr || !right_expr ||
        left_expr->type != ExpressionType::BOUND_COLUMN_REF ||
        right_expr->type != ExpressionType::BOUND_COLUMN_REF) {
        return false;
    }
    left = static_cast<BoundColumnRefExpression*>(left_expr)->binding;
    right = static_cast<BoundColumnRefExpression*>(right_expr)->binding;
    return true;
}

bool RelationStatisticsHelper::TryExtractColumnConstantComparison(Expression* expression,
                                                                  ColumnBinding& binding,
                                                                  BoundConstantExpression*& constant,
                                                                  std::string& op_name) const {
    if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
        return false;
    }

    auto* function = static_cast<BoundFunctionExpression*>(expression);
    if (!IsComparisonOperator(function->function_name) || function->children.size() != 2) {
        return false;
    }

    auto* left = UnwrapStatsCastExpression(function->children[0].get());
    auto* right = UnwrapStatsCastExpression(function->children[1].get());
    if (left->type == ExpressionType::BOUND_COLUMN_REF && right->type == ExpressionType::BOUND_CONSTANT) {
        binding = static_cast<BoundColumnRefExpression*>(left)->binding;
        constant = static_cast<BoundConstantExpression*>(right);
        op_name = function->function_name;
        return true;
    }
    if (left->type == ExpressionType::BOUND_CONSTANT && right->type == ExpressionType::BOUND_COLUMN_REF) {
        binding = static_cast<BoundColumnRefExpression*>(right)->binding;
        constant = static_cast<BoundConstantExpression*>(left);
        op_name = function->function_name;
        return true;
    }
    return false;
}

bool RelationStatisticsHelper::EstimateCountFilter(const AggregateOutputStats& aggregate_stats,
                                                   const std::string& op_name,
                                                   double constant_value,
                                                   size_t& estimated_cardinality) const {
    if (aggregate_stats.effective_input_cardinality == 0 || aggregate_stats.group_cardinality == 0) {
        estimated_cardinality = 0;
        return true;
    }

    const double input = static_cast<double>(aggregate_stats.effective_input_cardinality);
    const double groups = static_cast<double>(aggregate_stats.group_cardinality);

    auto clamp_selectivity = [&](double selectivity) {
        selectivity = std::max(0.0, std::min(1.0, selectivity));
        estimated_cardinality = ClampCardinality(selectivity * groups, aggregate_stats.group_cardinality);
    };

    if (op_name == "=") {
        if (aggregate_stats.is_count_star && constant_value < 1.0) {
            estimated_cardinality = 0;
            return true;
        }
        clamp_selectivity(groups / input);
        return true;
    }

    if (op_name == ">" || op_name == ">=") {
        double minimum_count = (op_name == ">")
            ? std::floor(constant_value) + 1.0
            : std::ceil(constant_value);
        if (aggregate_stats.is_count_star && minimum_count <= 1.0) {
            estimated_cardinality = aggregate_stats.group_cardinality;
            return true;
        }
        double selectivity = 1.0 - ((minimum_count - 1.0) * groups / input);
        clamp_selectivity(selectivity);
        return true;
    }

    if (op_name == "<" || op_name == "<=") {
        double maximum_count = (op_name == "<")
            ? std::ceil(constant_value) - 1.0
            : std::floor(constant_value);
        if (maximum_count < 1.0 && aggregate_stats.is_count_star) {
            estimated_cardinality = 0;
            return true;
        }
        double selectivity = maximum_count * groups / input;
        clamp_selectivity(selectivity);
        return true;
    }

    return false;
}

void RelationStatisticsHelper::CollectColumnRefs(Expression* expression, std::vector<ColumnBinding>& bindings) const {
    if (!expression) {
        return;
    }
    switch (expression->type) {
        case ExpressionType::BOUND_COLUMN_REF:
            bindings.push_back(static_cast<BoundColumnRefExpression*>(expression)->binding);
            break;
        case ExpressionType::BOUND_FUNCTION: {
            auto* function = static_cast<BoundFunctionExpression*>(expression);
            for (auto& child : function->children) {
                CollectColumnRefs(child.get(), bindings);
            }
            break;
        }
        case ExpressionType::BOUND_AGGREGATE: {
            auto* aggregate = static_cast<BoundAggregateExpression*>(expression);
            for (auto& child : aggregate->children) {
                CollectColumnRefs(child.get(), bindings);
            }
            if (aggregate->filter_expr) {
                CollectColumnRefs(aggregate->filter_expr.get(), bindings);
            }
            for (auto& ok : aggregate->order_by) {
                CollectColumnRefs(ok.expr.get(), bindings);
            }
            for (auto& da : aggregate->direct_args) {
                CollectColumnRefs(da.get(), bindings);
            }
            break;
        }
        case ExpressionType::BOUND_CONJUNCTION: {
            auto* conjunction = static_cast<BoundConjunctionExpression*>(expression);
            for (auto& child : conjunction->children) {
                CollectColumnRefs(child.get(), bindings);
            }
            break;
        }
        case ExpressionType::BOUND_SUBQUERY: {
            auto* subquery = static_cast<BoundSubqueryExpression*>(expression);
            for (auto& child : subquery->children) {
                CollectColumnRefs(child.get(), bindings);
            }
            break;
        }
        case ExpressionType::BOUND_CASE: {
            auto* c = static_cast<BoundCaseExpression*>(expression);
            for (auto& chk : c->case_checks) {
                CollectColumnRefs(chk.when_expr.get(), bindings);
                CollectColumnRefs(chk.then_expr.get(), bindings);
            }
            if (c->else_expr) {
                CollectColumnRefs(c->else_expr.get(), bindings);
            }
            break;
        }
        case ExpressionType::BOUND_CAST: {
            auto* cast = static_cast<BoundCastExpression*>(expression);
            CollectColumnRefs(cast->child.get(), bindings);
            break;
        }
        default:
            break;
    }
}

} // namespace yaap
