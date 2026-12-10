#include "join_order_cost_model.hpp"
#include "join_order_plan_node.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace yaap {

namespace {

bool IsEqualityPredicate(const Expression* expression) {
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
            if (IsEqualityPredicate(child.get())) {
                return true;
            }
        }
    }
    return false;
}

void CollectConnectingJoinFilters(
    const JoinOrderRelationSet& left_set,
    const JoinOrderRelationSet& right_set,
    const std::vector<const JoinOrderNeighborInfo*>& connections,
    std::vector<Expression*>& out_join_conditions,
    size_t& out_residual_filter_count,
    int& out_primary_join_type,
    bool& out_semi_outer_is_right) {
    out_join_conditions.clear();
    out_residual_filter_count = 0;
    out_primary_join_type = JOIN_INNER;
    out_semi_outer_is_right = false;

    bool has_inner = false;
    const JoinOrderFilterInfo* primary_non_inner = nullptr;
    std::set<const JoinOrderFilterInfo*> seen_filters;

    for (const auto* connection : connections) {
        if (!connection) {
            continue;
        }
        for (const auto* filter : connection->filters) {
            if (!filter || !seen_filters.insert(filter).second) {
                continue;
            }
            const bool left_matches =
                JoinOrderRelationSet::IsSubset(left_set, filter->left_set) &&
                JoinOrderRelationSet::IsSubset(right_set, filter->right_set);
            const bool right_matches =
                JoinOrderRelationSet::IsSubset(left_set, filter->right_set) &&
                JoinOrderRelationSet::IsSubset(right_set, filter->left_set);
            if (!(left_matches || right_matches)) {
                continue;
            }

            if (filter->from_residual_predicate) {
                out_residual_filter_count++;
                continue;
            }

            if (filter->condition.expression) {
                out_join_conditions.push_back(filter->condition.expression.get());
            }

            if (filter->join_type == JOIN_INNER) {
                has_inner = true;
            } else if (!primary_non_inner) {
                primary_non_inner = filter;
                out_semi_outer_is_right = (!left_matches && right_matches);
            }
        }
    }

    if (has_inner) {
        out_primary_join_type = JOIN_INNER;
        out_semi_outer_is_right = false;
    } else if (primary_non_inner) {
        out_primary_join_type = primary_non_inner->join_type;
    }
}

} // namespace

JoinOrderCostModel::JoinOrderCostModel(JoinOrderOptimizer& optimizer)
    : optimizer_(optimizer) {
}

size_t JoinOrderCostModel::EstimateCardinality(uint64_t left,
                                               uint64_t right,
                                               const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>>& plans,
                                               const std::vector<JoinOrderJoinRelation>& relations,
                                               const std::vector<const JoinOrderNeighborInfo*>& connections) const {
    RelationStatisticsHelper statistics_helper(optimizer_.stats_provider());
    auto left_stats = optimizer_.GetDPStats(left, plans, relations);
    auto right_stats = optimizer_.GetDPStats(right, plans, relations);
    if (left_stats.cardinality == 0 || right_stats.cardinality == 0) {
        return 0;
    }

    const auto& left_set = plans.find(left)->second->set;
    const auto& right_set = plans.find(right)->second->set;

    std::vector<Expression*> join_conditions;
    size_t residual_filter_count = 0;
    int primary_join_type = JOIN_INNER;
    bool semi_outer_is_right = false;
    CollectConnectingJoinFilters(left_set,
                                 right_set,
                                 connections,
                                 join_conditions,
                                 residual_filter_count,
                                 primary_join_type,
                                 semi_outer_is_right);

    double cardinality = static_cast<double>(
        statistics_helper.EstimateJoinCardinality(left_stats, right_stats, join_conditions));

    for (size_t idx = 0; idx < residual_filter_count; ++idx) {
        cardinality *= RelationStatisticsHelper::DEFAULT_SELECTIVITY;
    }

    if (cardinality < 1.0 && (left_stats.cardinality > 0 && right_stats.cardinality > 0)) {
        cardinality = 1.0;
    }
    if (IsSemiOrAntiJoinType(primary_join_type)) {
        const size_t outer_card = semi_outer_is_right ? right_stats.cardinality : left_stats.cardinality;
        cardinality = std::min(cardinality, static_cast<double>(outer_card));
    }
    constexpr double kMaxCardinality = 1e15;
    if (!std::isfinite(cardinality) || cardinality >= kMaxCardinality) {
        return static_cast<size_t>(1000000000000000ULL);
    }
    return static_cast<size_t>(std::ceil(cardinality));
}

double JoinOrderCostModel::ComputeCost(uint64_t left,
                                       uint64_t right,
                                       size_t join_cardinality,
                                       const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>>& plans,
                                       const std::vector<const JoinOrderNeighborInfo*>& connections) const {
    auto left_state = plans.find(left);
    auto right_state = plans.find(right);
    double cost = left_state->second->cost + right_state->second->cost + static_cast<double>(join_cardinality);

    bool has_equi_condition = false;
    const auto& left_set = left_state->second->set;
    const auto& right_set = right_state->second->set;
    for (const auto* connection : connections) {
        for (const auto* filter : connection->filters) {
            if (filter->from_residual_predicate) {
                continue;
            }
            bool left_matches =
                JoinOrderRelationSet::IsSubset(left_set, filter->left_set) &&
                JoinOrderRelationSet::IsSubset(right_set, filter->right_set);
            bool right_matches =
                JoinOrderRelationSet::IsSubset(left_set, filter->right_set) &&
                JoinOrderRelationSet::IsSubset(right_set, filter->left_set);
            if (!(left_matches || right_matches)) {
                continue;
            }
            if ((filter->has_left_binding && filter->has_right_binding) ||
                IsEqualityPredicate(filter->condition.expression.get())) {
                has_equi_condition = true;
                break;
            }
        }
        if (has_equi_condition) {
            break;
        }
    }

    if (!has_equi_condition &&
        left_state->second->cardinality > 1 &&
        right_state->second->cardinality > 1) {
        cost += static_cast<double>(left_state->second->cardinality) *
                static_cast<double>(right_state->second->cardinality);
    }
    return cost;
}

RelationStats JoinOrderCostModel::CombineStats(uint64_t left,
                                               uint64_t right,
                                               size_t join_cardinality,
                                               const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>>& plans,
                                               const std::vector<JoinOrderJoinRelation>& relations,
                                               const std::vector<const JoinOrderNeighborInfo*>& connections) const {
    auto left_stats = optimizer_.GetDPStats(left, plans, relations);
    auto right_stats = optimizer_.GetDPStats(right, plans, relations);
    RelationStatisticsHelper statistics_helper(optimizer_.stats_provider());
    auto stats = statistics_helper.CombineReorderableStats(left_stats, right_stats, join_cardinality);

    const auto& left_set = plans.find(left)->second->set;
    const auto& right_set = plans.find(right)->second->set;
    std::vector<Expression*> join_conditions;
    size_t residual_filter_count = 0;
    int primary_join_type = JOIN_INNER;
    bool semi_outer_is_right = false;
    CollectConnectingJoinFilters(left_set,
                                 right_set,
                                 connections,
                                 join_conditions,
                                 residual_filter_count,
                                 primary_join_type,
                                 semi_outer_is_right);

    if (IsSemiOrAntiJoinType(primary_join_type) && semi_outer_is_right) {
        statistics_helper.ApplyJoinStatsPropagation(
            stats, right_stats, left_stats, join_conditions, primary_join_type);
    } else {
        statistics_helper.ApplyJoinStatsPropagation(
            stats, left_stats, right_stats, join_conditions, primary_join_type);
    }
    return stats;
}

} // namespace yaap
