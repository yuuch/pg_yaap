#pragma once

#include <memory>

namespace yaap {

class LogicalOperator;
class StatsProvider;

enum class PlannerPass {
	DECORRELATE_DEPENDENT_JOIN,
	EXISTS_STYLE_MARK_CLEANUP,
	REDUNDANT_DELIM_CLEANUP
};

/*
 * Pass orchestrator for logical normalization and correlated subquery
 * decorrelation. Individual lowering, folding, pruning, and decorrelation
 * passes live in planner/lowering/, planner/decorrelation/, and rewrite/.
 */
class LogicalPlanner {
public:
	explicit LogicalPlanner(const StatsProvider *stats_provider = nullptr,
							bool verify_plan = false) noexcept
		: stats_provider_(stats_provider), verify_plan_(verify_plan) {}

	std::unique_ptr<LogicalOperator> Normalize(std::unique_ptr<LogicalOperator> plan);

private:
	void RunPass(PlannerPass pass, std::unique_ptr<LogicalOperator> &plan, bool &changed);
	void RunSubqueryCleanupLoop(std::unique_ptr<LogicalOperator> &plan, bool &changed);
	bool ShouldVerify() const noexcept
	{
		if (verify_plan_) {
			return true;
		}
#ifndef NDEBUG
		return true;
#else
		return false;
#endif
	}

	const StatsProvider *stats_provider_ = nullptr;
	bool verify_plan_ = false;
};

}  // namespace yaap
