#include "optimizer/rules/join_order/join_order_optimizer.hpp"

#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rules/join_order/join_order_plan_node.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace yaap {

OptimizerPass
JoinOrderOptimizer::Pass() const
{
	return OptimizerPass::JOIN_ORDER;
}

namespace {

bool
SubtreeGatedByDummyOrOnetimeGate(const LogicalOperator *op) noexcept
{
	if (!op) {
		return false;
	}
	if (IsOnetimeGateOperator(op) || IsDummyRootedGateSubtree(op)) {
		return true;
	}
	switch (op->type) {
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_WINDOW:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return op->children.size() == 1 &&
				   SubtreeGatedByDummyOrOnetimeGate(op->children[0].get());
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			return !static_cast<const LogicalAggregate *>(op)->groups.empty() &&
				   op->children.size() == 1 &&
				   SubtreeGatedByDummyOrOnetimeGate(op->children[0].get());
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return op->children.size() == 2 &&
				   (SubtreeGatedByDummyOrOnetimeGate(op->children[0].get()) ||
					SubtreeGatedByDummyOrOnetimeGate(op->children[1].get()));
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			if (op->children.size() != 2) {
				return false;
			}
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_INNER || j->join_type == JOIN_SEMI) {
				return SubtreeGatedByDummyOrOnetimeGate(op->children[0].get()) ||
					   SubtreeGatedByDummyOrOnetimeGate(op->children[1].get());
			}
			if (j->join_type == JOIN_LEFT || j->join_type == JOIN_ANTI ||
				j->join_type == JOIN_MARK || j->join_type == JOIN_SINGLE) {
				return SubtreeGatedByDummyOrOnetimeGate(op->children[0].get());
			}
			if (j->join_type == JOIN_RIGHT) {
				return SubtreeGatedByDummyOrOnetimeGate(op->children[1].get());
			}
			return false;
		}
		default:
			return false;
	}
}

bool
IsReorderableJoinNode(LogicalOperator *op)
{
	if (!op) {
		return false;
	}
	if (op->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
		if (op->children.size() == 2 && op->children[0] && op->children[1]) {
			if (IsOnetimeGateOperator(op->children[0].get()) ||
				IsOnetimeGateOperator(op->children[1].get())) {
				return false;
			}
			const bool c0_empty = (op->children[0]->estimated_cardinality == 0);
			const bool c1_empty = (op->children[1]->estimated_cardinality == 0);
			const bool c0_throws = !IsSubplanGuaranteedNonThrowing(
				op->children[0].get(), /*allow_single_join_if_at_most_one=*/false, true);
			const bool c1_throws = !IsSubplanGuaranteedNonThrowing(
				op->children[1].get(), /*allow_single_join_if_at_most_one=*/false, true);
			const bool c0_gated = SubtreeGatedByDummyOrOnetimeGate(op->children[0].get());
			const bool c1_gated = SubtreeGatedByDummyOrOnetimeGate(op->children[1].get());
			if ((c0_gated || c1_gated) && (c0_throws || c1_throws)) {
				return false;
			}
			if ((c0_empty && c1_throws) || (c1_empty && c0_throws)) {
				return false;
			}
		}
		return true;
	}
	if (op->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		return false;
	}
	auto *join = static_cast<LogicalComparisonJoin *>(op);
	return !join->dependent && !join->null_keys_match &&
		   (join->join_type == JOIN_INNER ||
			(IsSemiOrAntiJoinType(join->join_type) && !join->conditions.empty()));
}

void
RecomputeBinaryOperatorCardinality(LogicalOperator *plan, const StatsProvider *stats_provider)
{
	if (!plan) {
		return;
	}
	RelationStatisticsHelper statistics_helper(stats_provider);
	statistics_helper.RecomputeBinaryOperatorCardinality(*plan, /*cap_delim_rhs=*/false);
}

}  // namespace

bool
JoinOrderOptimizer::IsReorderableJoinTree(LogicalOperator *op)
{
	if (!op) {
		return false;
	}
	if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
		return op->children.size() == 1 && op->children[0] && IsReorderableJoinTree(op->children[0].get());
	}
	return IsReorderableJoinNode(op);
}

bool
JoinOrderOptimizer::IsSafeJoinOrderTree(LogicalOperator *op)
{
	if (!op) {
		return false;
	}

	switch (op->type) {
		case LogicalOperatorType::LOGICAL_GET:
		case LogicalOperatorType::LOGICAL_DUMMY:
		case LogicalOperatorType::LOGICAL_VALUES:
		case LogicalOperatorType::LOGICAL_DELIM_GET:
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
		case LogicalOperatorType::LOGICAL_CTE_REF:
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
		case LogicalOperatorType::LOGICAL_WINDOW:
			return true;
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_LIMIT:
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			return op->children.size() == 1 && op->children[0] && IsSafeJoinOrderTree(op->children[0].get());
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			return op->children.size() == 2 && op->children[0] && op->children[1] &&
				   IsSafeJoinOrderTree(op->children[0].get()) &&
				   IsSafeJoinOrderTree(op->children[1].get());
		default:
			return false;
	}
}

void
JoinOrderOptimizer::ExtractJoinGraph(std::unique_ptr<LogicalOperator> plan,
									 std::vector<JoinRelation> &relations,
									 std::vector<JoinCondition> &conditions)
{
	if (!plan) {
		return;
	}

	if (plan->type == LogicalOperatorType::LOGICAL_FILTER &&
		plan->children.size() == 1 &&
		plan->children[0] &&
		IsReorderableJoinTree(plan->children[0].get())) {
		auto *filter = static_cast<LogicalFilter *>(plan.get());
		for (auto &expression : filter->expressions) {
			if (expression && expression->type == ExpressionType::BOUND_CONJUNCTION) {
				auto *conjunction = static_cast<BoundConjunctionExpression *>(expression.get());
				if (conjunction->conjunction_kind == ConjunctionKind::AND) {
					for (auto &child : conjunction->children) {
						JoinCondition jc;
						jc.expression = std::move(child);
						jc.join_type = JOIN_INNER;
						conditions.push_back(std::move(jc));
					}
					continue;
				}
			}
			JoinCondition jc;
			jc.expression = std::move(expression);
			jc.join_type = JOIN_INNER;
			conditions.push_back(std::move(jc));
		}
		ExtractJoinGraph(std::move(plan->children[0]), relations, conditions);
		return;
	}

	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
		plan->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
		if (plan->children.size() != 2 || !plan->children[0] || !plan->children[1]) {
			std::set<size_t> output_tables;
			CollectOutputTables(plan.get(), output_tables);
			RelationStatisticsHelper statistics_helper(stats_provider_);
			auto relation_stats = statistics_helper.Extract(*plan);
			relations.push_back({std::move(plan), std::move(output_tables), 0, std::move(relation_stats)});
			relations.back().estimated_cardinality = relations.back().plan->estimated_cardinality;
			relations.back().stats.cardinality = relations.back().estimated_cardinality;
			return;
		}

		if (IsReorderableJoinNode(plan.get())) {
			if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
				plan->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				plan->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
				auto *join = static_cast<LogicalComparisonJoin *>(plan.get());
				if (IsSemiOrAntiJoinType(join->join_type)) {
					std::set<size_t> outer_tables;
					CollectOutputTables(plan->children[0].get(), outer_tables);
					auto inner_subplan = Rewrite(std::move(plan->children[1]));
					if (!inner_subplan) {
						return;
					}
					auto semi_conds = std::move(join->conditions);
					const int semi_join_type = join->join_type;
					const bool semi_invert = join->invert_result;

					ExtractJoinGraph(std::move(plan->children[0]), relations, conditions);

					const size_t inner_rel_idx = relations.size();
					std::set<size_t> inner_output_tables;
					CollectOutputTables(inner_subplan.get(), inner_output_tables);
					RelationStatisticsHelper statistics_helper(stats_provider_);
					auto inner_stats = statistics_helper.Extract(*inner_subplan);
					relations.push_back({std::move(inner_subplan),
										 std::move(inner_output_tables),
										 0,
										 std::move(inner_stats)});
					relations.back().estimated_cardinality =
						relations.back().plan->estimated_cardinality;
					relations.back().stats.cardinality =
						relations.back().estimated_cardinality;

					const uint32_t gid = ++next_semi_group_id_;
					auto push_semi_cond = [&](auto &&self, std::unique_ptr<Expression> expr) -> void {
						if (!expr) {
							return;
						}
						if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
							auto *conj = static_cast<BoundConjunctionExpression *>(expr.get());
							if (conj->conjunction_kind == ConjunctionKind::AND) {
								for (auto &ch : conj->children) {
									self(self, std::move(ch));
								}
								return;
							}
						}
						JoinCondition jc;
						jc.expression = std::move(expr);
						jc.join_type = semi_join_type;
						jc.invert_result = semi_invert;
						jc.preserve_join_sides = true;
						jc.semi_group_id = gid;
						jc.semi_inner_rel_idx = inner_rel_idx;
						jc.semi_outer_tables = outer_tables;
						conditions.push_back(std::move(jc));
					};
					for (auto &condition : semi_conds) {
						push_semi_cond(push_semi_cond, std::move(condition));
					}
					return;
				}
				for (auto &condition : join->conditions) {
					JoinCondition jc;
					jc.expression = std::move(condition);
					jc.join_type = join->join_type;
					jc.invert_result = join->invert_result;
					conditions.push_back(std::move(jc));
				}
			}

			ExtractJoinGraph(std::move(plan->children[0]), relations, conditions);
			ExtractJoinGraph(std::move(plan->children[1]), relations, conditions);
			return;
		}

		for (auto &child : plan->children) {
			child = Rewrite(std::move(child));
			if (!child) {
				return;
			}
		}
		RecomputeBinaryOperatorCardinality(plan.get(), stats_provider_);
		std::set<size_t> output_tables;
		CollectOutputTables(plan.get(), output_tables);
		RelationStatisticsHelper statistics_helper(stats_provider_);
		auto relation_stats = statistics_helper.Extract(*plan);
		relations.push_back({std::move(plan), std::move(output_tables), 0, std::move(relation_stats)});
		relations.back().estimated_cardinality = relations.back().plan->estimated_cardinality;
		relations.back().stats.cardinality = relations.back().estimated_cardinality;
		return;
	}

	if (plan->children.size() == 1 && plan->children[0] && IsSafeJoinOrderTree(plan->children[0].get())) {
		plan->children[0] = Rewrite(std::move(plan->children[0]));
		if (!plan->children[0]) {
			return;
		}
		RelationStatisticsHelper statistics_helper(stats_provider_);
		auto wrapper_stats = statistics_helper.Extract(*plan);
		plan->estimated_cardinality = wrapper_stats.cardinality;
		plan->children[0]->estimated_cardinality = statistics_helper.Extract(*plan->children[0]).cardinality;
		std::set<size_t> output_tables;
		CollectOutputTables(plan.get(), output_tables);
		relations.push_back({std::move(plan), std::move(output_tables), wrapper_stats.cardinality, std::move(wrapper_stats)});
		relations.back().estimated_cardinality = relations.back().plan->estimated_cardinality;
		relations.back().stats.cardinality = relations.back().estimated_cardinality;
		return;
	}

	for (auto &child : plan->children) {
		if (child) {
			child = Rewrite(std::move(child));
		}
	}
	std::set<size_t> output_tables;
	CollectOutputTables(plan.get(), output_tables);
	RelationStatisticsHelper statistics_helper(stats_provider_);
	auto relation_stats = statistics_helper.Extract(*plan);
	relations.push_back({std::move(plan), std::move(output_tables), 0, std::move(relation_stats)});
	relations.back().estimated_cardinality = relations.back().plan->estimated_cardinality;
	relations.back().stats.cardinality = relations.back().estimated_cardinality;
}

std::vector<uint64_t>
JoinOrderOptimizer::FindJoinComponents(const std::vector<JoinRelation> &relations,
									   const std::vector<JoinCondition> &conditions)
{
	if (relations.empty()) {
		return {};
	}

	std::vector<size_t> parent(relations.size());
	std::vector<size_t> rank(relations.size(), 0);
	for (size_t idx = 0; idx < relations.size(); ++idx) {
		parent[idx] = idx;
	}

	auto find_root = [&](auto &&self, size_t idx) -> size_t {
		if (parent[idx] == idx) {
			return idx;
		}
		parent[idx] = self(self, parent[idx]);
		return parent[idx];
	};

	auto unite = [&](size_t left, size_t right) {
		auto left_root = find_root(find_root, left);
		auto right_root = find_root(find_root, right);
		if (left_root == right_root) {
			return;
		}
		if (rank[left_root] < rank[right_root]) {
			std::swap(left_root, right_root);
		}
		parent[right_root] = left_root;
		if (rank[left_root] == rank[right_root]) {
			rank[left_root]++;
		}
	};

	for (const auto &condition : conditions) {
		if (condition.from_residual_predicate) {
			continue;
		}
		if (__builtin_popcountll(condition.relation_mask) < 2) {
			continue;
		}

		std::vector<size_t> members;
		for (size_t idx = 0; idx < relations.size(); ++idx) {
			if ((condition.relation_mask & (uint64_t{1} << idx)) != 0) {
				members.push_back(idx);
			}
		}

		for (size_t idx = 1; idx < members.size(); ++idx) {
			unite(members[0], members[idx]);
		}
	}

	std::map<size_t, uint64_t> components;
	for (size_t idx = 0; idx < relations.size(); ++idx) {
		auto root = find_root(find_root, idx);
		components[root] |= (uint64_t{1} << idx);
	}

	std::vector<uint64_t> result;
	result.reserve(components.size());
	for (auto &entry : components) {
		result.push_back(entry.second);
	}
	return result;
}

uint64_t
JoinOrderOptimizer::ReferencedRelationMask(Expression *expression,
										   const std::vector<JoinRelation> &relations)
{
	std::set<size_t> referenced_tables;
	CollectReferencedTables(expression, referenced_tables);

	uint64_t mask = 0;
	for (size_t relation_idx = 0; relation_idx < relations.size(); ++relation_idx) {
		for (auto table_idx : referenced_tables) {
			if (relations[relation_idx].output_tables.find(table_idx) != relations[relation_idx].output_tables.end()) {
				mask |= (uint64_t{1} << relation_idx);
				break;
			}
		}
	}
	return mask;
}

RelationStats
JoinOrderOptimizer::GetDPStats(
	uint64_t mask,
	const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>> &plans,
	const std::vector<JoinRelation> &relations) const
{
	if ((mask & (mask - 1)) == 0) {
		size_t relation_idx = 0;
		while (((uint64_t{1} << relation_idx) & mask) == 0) {
			relation_idx++;
		}
		return relations[relation_idx].stats;
	}

	auto stats_entry = dp_stats_.find(mask);
	if (stats_entry != dp_stats_.end()) {
		return stats_entry->second;
	}

	auto plan_entry = plans.find(mask);
	if (plan_entry == plans.end()) {
		return RelationStats{};
	}

	const auto &node = *plan_entry->second;
	if (node.is_leaf) {
		return RelationStats{};
	}

	auto left_stats = GetDPStats(node.left_set.mask, plans, relations);
	auto right_stats = GetDPStats(node.right_set.mask, plans, relations);
	RelationStatisticsHelper statistics_helper(stats_provider_);
	return statistics_helper.CombineReorderableStats(left_stats, right_stats, node.cardinality);
}

}  // namespace yaap
