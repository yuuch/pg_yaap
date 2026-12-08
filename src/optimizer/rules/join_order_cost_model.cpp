#include "join_order_cost_model.hpp"
#include "join_order_plan_node.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <utility>

namespace yaap {

namespace {

bool IsEqualityJoinExpression(const Expression* expr) {
    if (!expr) {
        return false;
    }
    if (expr->type == ExpressionType::BOUND_FUNCTION) {
        const auto* fn = static_cast<const BoundFunctionExpression*>(expr);
        return fn->function_name == "=" && fn->children.size() == 2;
    }
    if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
        const auto* conj = static_cast<const BoundConjunctionExpression*>(expr);
        if (conj->conjunction_kind != ConjunctionKind::AND || conj->children.empty()) {
            return false;
        }
        for (const auto& child : conj->children) {
            if (!IsEqualityJoinExpression(child.get())) {
                return false;
            }
        }
        return true;
    }
    return false;
}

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

void PropagateEquivalentColumnStats(RelationStats& stats,
                                    const JoinOrderFilterInfo& filter,
                                    RelationStatisticsHelper& statistics_helper) {
    if (!filter.has_left_binding || !filter.has_right_binding ||
        !IsEqualityJoinExpression(filter.condition.expression.get())) {
        return;
    }

    if (filter.join_type == JOIN_INNER) {
        UnionEquiv(stats.equiv_parent,
                   MakeColumnBindingKey(filter.left_binding),
                   MakeColumnBindingKey(filter.right_binding));
    }

    auto left_column = statistics_helper.LookupColumnStats(stats, filter.left_binding);
    auto right_column = statistics_helper.LookupColumnStats(stats, filter.right_binding);
    if (!left_column.has_stats && !right_column.has_stats) {
        return;
    }

    size_t unified_distinct = 0;
    if (left_column.has_stats && left_column.distinct.distinct_count > 0) {
        unified_distinct = left_column.distinct.distinct_count;
    }
    if (right_column.has_stats && right_column.distinct.distinct_count > 0) {
        unified_distinct = unified_distinct == 0
            ? right_column.distinct.distinct_count
            : std::min(unified_distinct, right_column.distinct.distinct_count);
    }

    size_t unified_base_distinct = 0;
    if (left_column.has_stats && left_column.base_distinct_count > 0) {
        unified_base_distinct = left_column.base_distinct_count;
    }
    if (right_column.has_stats && right_column.base_distinct_count > 0) {
        unified_base_distinct = unified_base_distinct == 0
            ? right_column.base_distinct_count
            : std::min(unified_base_distinct, right_column.base_distinct_count);
    }

    auto apply_column = [&](ColumnBinding binding, ColumnStats column, const ColumnStats& fallback) {
        if (!column.has_stats) {
            column = fallback;
            column.binding = binding;
        }
        if (column.has_stats && unified_distinct > 0) {
            column.distinct.distinct_count = unified_distinct;
        }
        if (column.has_stats && unified_base_distinct > 0) {
            column.base_distinct_count = unified_base_distinct;
        }
        if (column.has_stats) {
            stats.column_stats[MakeColumnBindingKey(binding)] = column;
        }
    };

    if (left_column.has_stats || right_column.has_stats) {
        apply_column(filter.left_binding, left_column, right_column);
        apply_column(filter.right_binding, right_column, left_column);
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

	std::vector<Expression*> join_conditions;
	size_t residual_filter_count = 0;
	size_t non_equi_join_count = 0;
	std::set<const JoinOrderFilterInfo*> seen_filters;
	const auto& left_set = plans.find(left)->second->set;
	const auto& right_set = plans.find(right)->second->set;
	double cardinality = static_cast<double>(left_stats.cardinality) * static_cast<double>(right_stats.cardinality);
	bool used_column_stats = false;
	std::vector<JoinKeyStats> join_key_stats;
	auto cut_equiv = left_stats.equiv_parent;
	for (const auto& kv : right_stats.equiv_parent) {
		UnionEquiv(cut_equiv, kv.first, kv.second);
	}
    for (const auto* connection : connections) {
        for (const auto* filter : connection->filters) {
            if (!seen_filters.insert(filter).second) {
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
			if (filter->from_residual_predicate ||
				!IsEqualityJoinExpression(filter->condition.expression.get())) {
				residual_filter_count++;
			} else {
				if (filter->has_left_binding && filter->has_right_binding) {
					auto actual_left_binding = left_matches ? filter->left_binding : filter->right_binding;
					auto actual_right_binding = left_matches ? filter->right_binding : filter->left_binding;
					auto left_column = statistics_helper.LookupColumnStats(left_stats, actual_left_binding);
					auto right_column = statistics_helper.LookupColumnStats(right_stats, actual_right_binding);
					if (!left_column.has_stats || !right_column.has_stats) {
						std::swap(actual_left_binding, actual_right_binding);
						left_column = statistics_helper.LookupColumnStats(left_stats, actual_left_binding);
						right_column = statistics_helper.LookupColumnStats(right_stats, actual_right_binding);
					}
					if (!UnionEquiv(cut_equiv,
									MakeColumnBindingKey(actual_left_binding),
									MakeColumnBindingKey(actual_right_binding))) {
						continue;
					}
					if (left_column.has_stats && right_column.has_stats &&
						left_column.distinct.distinct_count > 0 && right_column.distinct.distinct_count > 0) {
						const double eff_div = RelationStatisticsHelper::EstimateKeyJoinDivisor(
							left_column, left_stats, right_column, right_stats);
						const size_t l_tid = left_column.base_table_index != SIZE_MAX
							? left_column.base_table_index
							: actual_left_binding.table_index.index;
						const size_t r_tid = right_column.base_table_index != SIZE_MAX
							? right_column.base_table_index
							: actual_right_binding.table_index.index;
						join_key_stats.push_back(JoinKeyStats{
							left_column.distinct.distinct_count,
							right_column.distinct.distinct_count,
							left_column.base_cardinality,
							right_column.base_cardinality,
							l_tid,
							r_tid,
							eff_div,
							left_column.base_distinct_count,
							right_column.base_distinct_count});
						used_column_stats = true;
						continue;
					}
				}
				if (!IsEqualityPredicate(filter->condition.expression.get())) {
					non_equi_join_count++;
				}
				join_conditions.push_back(filter->condition.expression.get());
            }
		}
	}

	if (used_column_stats) {
		double divisor = RelationStatisticsHelper::EstimateCompositeJoinDivisor(
			join_key_stats, left_stats.cardinality, right_stats.cardinality);
		if (divisor > 1.0) {
			cardinality /= divisor;
		}
		for (size_t idx = 0; idx < non_equi_join_count; ++idx) {
			cardinality *= RelationStatisticsHelper::DEFAULT_SELECTIVITY;
		}
	}

	int primary_join_type = 0;
	for (const auto* connection : connections) {
		for (const auto* filter : connection->filters) {
			if (filter->from_residual_predicate) {
				continue;
			}
			if (filter->join_type == JOIN_INNER) {
				primary_join_type = JOIN_INNER;
				goto join_type_resolved;
			}
			if (primary_join_type == JOIN_INNER) {
				primary_join_type = filter->join_type;
			}
		}
	}
join_type_resolved:

	if (!used_column_stats && !join_conditions.empty()) {
		cardinality = static_cast<double>(
			statistics_helper.EstimateJoinCardinality(left_stats, right_stats, join_conditions));
	}

	for (size_t idx = 0; idx < residual_filter_count; ++idx) {
		cardinality *= RelationStatisticsHelper::DEFAULT_SELECTIVITY;
	}

	if (cardinality < 1.0 && (left_stats.cardinality > 0 && right_stats.cardinality > 0)) {
		cardinality = 1.0;
	}
	if (IsSemiOrAntiJoinType(primary_join_type)) {
		cardinality = std::min(cardinality, static_cast<double>(left_stats.cardinality));
	}
	constexpr double kMaxCardinality = 1e15;
	if (!std::isfinite(cardinality) || cardinality >= kMaxCardinality) {
		return static_cast<size_t>(1000000000000000ULL);
	}
    return static_cast<size_t>(cardinality);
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
    std::set<const JoinOrderFilterInfo*> seen_filters;
    for (const auto* connection : connections) {
        for (const auto* filter : connection->filters) {
            if (!seen_filters.insert(filter).second || filter->from_residual_predicate) {
                continue;
            }
            PropagateEquivalentColumnStats(stats, *filter, statistics_helper);
        }
    }
    return stats;
}

} // namespace yaap
