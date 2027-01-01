#include "optimizer/physical/physical_plan_cost.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace yaap {

PhysicalPlanCost
EstimatePhysicalOperatorCost(const PhysicalOperator *op) noexcept
{
	if (op == nullptr)
		return {0.0, 0.01};

	const double raw_rows = static_cast<double>(op->estimated_cardinality);
	const double est_rows = std::max(1.0, raw_rows);
	auto child_cost = [&](size_t idx) noexcept -> PhysicalPlanCost {
		return (idx < op->children.size() && op->children[idx] != nullptr)
			? EstimatePhysicalOperatorCost(op->children[idx].get())
			: PhysicalPlanCost{0.0, 0.0};
	};
	auto child_rows = [&](size_t idx) noexcept -> double {
		return (idx < op->children.size() && op->children[idx] != nullptr)
			? std::max(1.0, static_cast<double>(op->children[idx]->estimated_cardinality))
			: 1.0;
	};

	PhysicalPlanCost res{};
	switch (op->type)
	{
		case PhysicalOperatorType::TABLE_SCAN:
		{
			const auto *scan = static_cast<const PhysicalTableScan *>(op);
			const bool is_indexed = scan->access_path.IsIndexOrBitmap();
			res.startup = is_indexed ? 0.5 : 0.0;
			res.total = res.startup + est_rows * (is_indexed ? 0.004 : 0.003);
			break;
		}
		case PhysicalOperatorType::HEAP_FETCH:
		{
			const auto c = child_cost(0);
			res.startup = c.startup;
			res.total = c.total + est_rows * 0.005;
			break;
		}
		case PhysicalOperatorType::DUMMY_SCAN:
		case PhysicalOperatorType::VALUES_SCAN:
		case PhysicalOperatorType::DELIM_SCAN:
		case PhysicalOperatorType::CTE_SCAN:
		{
			res.startup = 0.0;
			res.total = raw_rows * 0.002;
			break;
		}
		case PhysicalOperatorType::PROJECTION:
		case PhysicalOperatorType::FILTER:
		{
			const auto c = child_cost(0);
			res.startup = c.startup;
			res.total = c.total + child_rows(0) * 0.001;
			break;
		}
		case PhysicalOperatorType::LIMIT:
		{
			const auto c = child_cost(0);
			const double frac = std::clamp(raw_rows / child_rows(0), 0.0, 1.0);
			res.startup = c.startup;
			res.total = c.startup + (c.total - c.startup) * frac;
			break;
		}
		case PhysicalOperatorType::TOP_N:
		case PhysicalOperatorType::ORDER_BY:
		{
			const auto c = child_cost(0);
			const double in_rows = child_rows(0);
			const double heap_basis =
				(op->type == PhysicalOperatorType::TOP_N) ? est_rows : in_rows;
			const double sort_work =
				in_rows * 0.0025 * std::max(1.0, std::log2(std::max(2.0, heap_basis)));
			res.startup = c.total + sort_work;
			res.total = res.startup + est_rows * 0.001;
			break;
		}
		case PhysicalOperatorType::HASH_GROUP_BY:
		case PhysicalOperatorType::DISTINCT:
		case PhysicalOperatorType::WINDOW:
		{
			const auto c = child_cost(0);
			res.startup = c.total + child_rows(0) * 0.003;
			res.total = res.startup + est_rows * 0.001;
			break;
		}
		case PhysicalOperatorType::HASH_JOIN:
		case PhysicalOperatorType::RANGE_JOIN:
		case PhysicalOperatorType::CROSS_PRODUCT:
		{
			bool build_left = false;
			if (op->type == PhysicalOperatorType::HASH_JOIN)
				build_left = static_cast<const PhysicalHashJoin *>(op)->BuildLeft();
			else if (op->type == PhysicalOperatorType::RANGE_JOIN)
				build_left = static_cast<const PhysicalRangeJoin *>(op)->build_left;
			else
				build_left = static_cast<const PhysicalCrossProduct *>(op)->build_left;

			const size_t build_idx = build_left ? 0u : 1u;
			const size_t probe_idx = build_left ? 1u : 0u;
			const auto bc = child_cost(build_idx);
			const auto pc = child_cost(probe_idx);
			const double brows = child_rows(build_idx);
			const double prows = child_rows(probe_idx);
			res.startup = bc.total + brows * 0.003 + pc.startup;
			res.total = res.startup + (pc.total - pc.startup) + prows * 0.002 + raw_rows * 0.001;
			break;
		}
		case PhysicalOperatorType::MATERIALIZED_CTE:
		{
			const auto prod = child_cost(0);
			const auto cons = child_cost(1);
			res.startup = prod.total + cons.startup;
			res.total = prod.total + cons.total;
			break;
		}
		case PhysicalOperatorType::RECURSIVE_CTE:
		{
			const auto seed = child_cost(0);
			const auto step = child_cost(1);
			const auto cons = child_cost(2);
			const double work_total = seed.total + 4.0 * step.total;
			res.startup = work_total + cons.startup;
			res.total = work_total + cons.total;
			break;
		}
		default:
		{
			double sum_total = 0.0;
			for (size_t i = 0; i < op->children.size(); ++i)
				sum_total += child_cost(i).total;
			res.startup = 0.0;
			res.total = sum_total + est_rows * 0.002;
			break;
		}
	}

	if (!std::isfinite(res.startup) || res.startup < 0.0)
		res.startup = 0.0;
	if (!std::isfinite(res.total) || res.total < res.startup)
		res.total = res.startup;
	if (res.total < 0.01)
		res.total = 0.01;
	return res;
}

PhysicalPlanCost
EstimatePhysicalPlanCost(const PhysicalPlan &plan) noexcept
{
	return plan.Empty() ? PhysicalPlanCost{0.0, 0.01}
						: EstimatePhysicalOperatorCost(plan.root.get());
}

}  // namespace yaap
