#pragma once

#include "optimizer/rules/optimizer_rule.hpp"
#include "optimizer/statistics/relation_statistics.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace yaap {

class Expression;
class LogicalOperator;
class JoinOrderPlanEnumerator;
class JoinOrderCostModel;
class JoinOrderQueryGraphManager;
class JoinOrderDPJoinNode;

struct JoinOrderJoinRelation {
	std::unique_ptr<LogicalOperator> plan;
	std::set<size_t> output_tables;
	size_t estimated_cardinality = 0;
	RelationStats stats;
};

struct JoinOrderJoinCondition {
	std::unique_ptr<Expression> expression;
	uint64_t relation_mask = 0;
	uint64_t left_relation_mask = 0;
	uint64_t right_relation_mask = 0;
	int join_type = 0;
	bool invert_result = false;
	bool from_residual_predicate = false;
	bool preserve_join_sides = false;
	uint32_t semi_group_id = 0;
	size_t semi_inner_rel_idx = SIZE_MAX;
	std::set<size_t> semi_outer_tables;
};

class JoinOrderOptimizer : public OptimizerRule {
public:
	explicit JoinOrderOptimizer(const StatsProvider *stats_provider = nullptr) noexcept
		: stats_provider_(stats_provider) {}

	OptimizerPass Pass() const override;
	std::unique_ptr<LogicalOperator> Optimize(std::unique_ptr<LogicalOperator> plan) override;
	const StatsProvider * stats_provider() const noexcept { return stats_provider_; }

private:
	friend class JoinOrderPlanEnumerator;
	friend class JoinOrderCostModel;
	friend class JoinOrderQueryGraphManager;

	using JoinRelation = JoinOrderJoinRelation;
	using JoinCondition = JoinOrderJoinCondition;

	std::unique_ptr<LogicalOperator> Rewrite(std::unique_ptr<LogicalOperator> plan);
	bool IsReorderableJoinTree(LogicalOperator *op);
	bool IsSafeJoinOrderTree(LogicalOperator *op);
	void ExtractJoinGraph(std::unique_ptr<LogicalOperator> plan,
						  std::vector<JoinRelation> &relations,
						  std::vector<JoinCondition> &conditions);
	std::vector<uint64_t> FindJoinComponents(const std::vector<JoinRelation> &relations,
											 const std::vector<JoinCondition> &conditions);
	std::unique_ptr<LogicalOperator> OptimizeJoinSubset(uint64_t subset_mask,
														std::vector<JoinRelation> &relations,
														const std::vector<JoinCondition> &conditions);
	uint64_t ReferencedRelationMask(Expression *expression, const std::vector<JoinRelation> &relations);
	RelationStats GetDPStats(uint64_t mask,
							 const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>> &plans,
							 const std::vector<JoinRelation> &relations) const;

	const StatsProvider *stats_provider_ = nullptr;
	std::map<uint64_t, RelationStats> dp_stats_;
	uint32_t next_semi_group_id_ = 0;
};

}  // namespace yaap
