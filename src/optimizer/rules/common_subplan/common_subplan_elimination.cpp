#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rules/subtree_rewrite.hpp"
#include "optimizer/rules/common_subplan/subplan_signature.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace yaap {

namespace {


bool
IsAncestorOf(const LogicalOperator *anc, const LogicalOperator *target)
{
	if (!anc)
		return false;
	if (anc == target)
		return true;
	for (const auto &ch : anc->children)
	{
		if (IsAncestorOf(ch.get(), target))
			return true;
	}
	return false;
}

std::unique_ptr<LogicalOperator> *
FindSlotForPointer(std::unique_ptr<LogicalOperator> &cur, const LogicalOperator *target)
{
	if (cur.get() == target)
		return &cur;
	if (!cur)
		return nullptr;
	for (auto &ch : cur->children)
	{
		if (auto *found = FindSlotForPointer(ch, target))
			return found;
	}
	return nullptr;
}

std::unique_ptr<LogicalOperator> *
FindLCASlot(std::unique_ptr<LogicalOperator> &cur,
			const std::vector<LogicalOperator *> &targets)
{
	if (!cur)
		return nullptr;
	for (auto *t : targets)
	{
		if (!IsAncestorOf(cur.get(), t))
			return nullptr;
	}
	for (auto &ch : cur->children)
	{
		if (auto *deeper = FindLCASlot(ch, targets))
			return deeper;
	}
	return &cur;
}

bool
SubplanNonThrowingOutsideTargets(const LogicalOperator *op,
								 const std::set<const LogicalOperator *> &skip_targets)
{
	if (op == nullptr || skip_targets.count(op) != 0)
		return true;
	if (OperatorLocalConditionMayThrow(op))
		return false;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (const auto &e : static_cast<const LogicalProjection *>(op)->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			for (const auto &g : agg->groups)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(g.get()))
					return false;
			}
			for (const auto &e : agg->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT:
			for (const auto &e : static_cast<const LogicalDistinct *>(op)->expressions)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder *>(op)->orders)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(o.expression.get()))
					return false;
			}
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(*op);
			if (WindowClausesMayThrow(win))
				return false;
			for (const auto &we : win.window_exprs)
			{
				if (WindowExprMayThrow(we))
					return false;
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const LogicalValues *>(op)->rows)
			{
				for (const auto &e : row)
				{
					if (!IsGuaranteedNonThrowingOptimizerExpr(e.get()))
						return false;
				}
			}
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *j = static_cast<const LogicalComparisonJoin *>(op);
			if (j->join_type == JOIN_SINGLE &&
				(op->children.size() != 2 ||
				 !(IsSubplanProvablyAtMostOneRow(op->children[1].get()) ||
				   IsSubtreeStaticallyEmpty(op->children[1].get()))))
			{
				return false;
			}
			break;
		}
		default:
			break;
	}
	for (const auto &ch : op->children)
	{
		if (!SubplanNonThrowingOutsideTargets(ch.get(), skip_targets))
			return false;
	}
	return true;
}

bool
PathFromLcaIsUnconditionallyExecuted(const LogicalOperator *cur,
									 const LogicalOperator *target,
									 const std::set<const LogicalOperator *> &skip_targets)
{
	if (!cur)
		return false;
	if (cur == target)
		return true;

	auto is_safe_sibling = [&](const LogicalOperator *op) {
		return op != nullptr &&
			   !IsOnetimeGateOperator(op) &&
			   !IsDummyRootedGateSubtree(op, /*include_row_gates_and_joins=*/true) &&
			   DeriveCardinalityBounds(op).min_rows >= 1 &&
			   SubplanNonThrowingOutsideTargets(op, skip_targets);
	};

	switch (cur->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION:
			if (static_cast<const LogicalProjection *>(cur)->guards.is_onetime_gate)
				return false;
			return cur->children.size() == 1 &&
				   PathFromLcaIsUnconditionallyExecuted(cur->children[0].get(), target, skip_targets);
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		case LogicalOperatorType::LOGICAL_DISTINCT:
		case LogicalOperatorType::LOGICAL_ORDER:
		case LogicalOperatorType::LOGICAL_WINDOW:
			return cur->children.size() == 1 &&
				   PathFromLcaIsUnconditionallyExecuted(cur->children[0].get(), target, skip_targets);
		case LogicalOperatorType::LOGICAL_SET_OPERATION: {
			const auto *setop = static_cast<const LogicalSetOperation *>(cur);
			if (setop->setop_type != SetOperationType::UNION || !setop->all)
				return false;
			for (const auto &ch : cur->children)
			{
				if (IsAncestorOf(ch.get(), target))
					return PathFromLcaIsUnconditionallyExecuted(ch.get(), target, skip_targets);
			}
			return false;
		}
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			if (cur->children.size() != 2)
				return false;
			if (IsAncestorOf(cur->children[0].get(), target))
			{
				return is_safe_sibling(cur->children[1].get()) &&
					   PathFromLcaIsUnconditionallyExecuted(cur->children[0].get(), target, skip_targets);
			}
			if (IsAncestorOf(cur->children[1].get(), target))
			{
				return is_safe_sibling(cur->children[0].get()) &&
					   PathFromLcaIsUnconditionallyExecuted(cur->children[1].get(), target, skip_targets);
			}
			return false;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			const auto *join = static_cast<const LogicalComparisonJoin *>(cur);
			if (join->dependent || cur->children.size() != 2)
				return false;
			if (join->join_type == JOIN_INNER)
			{
				if (IsAncestorOf(cur->children[0].get(), target))
				{
					return is_safe_sibling(cur->children[1].get()) &&
						   PathFromLcaIsUnconditionallyExecuted(cur->children[0].get(), target, skip_targets);
				}
				if (IsAncestorOf(cur->children[1].get(), target))
				{
					return is_safe_sibling(cur->children[0].get()) &&
						   PathFromLcaIsUnconditionallyExecuted(cur->children[1].get(), target, skip_targets);
				}
				return false;
			}
			if (join->join_type == JOIN_LEFT ||
				join->join_type == JOIN_SEMI ||
				join->join_type == JOIN_ANTI ||
				join->join_type == JOIN_MARK ||
				join->join_type == JOIN_SINGLE)
			{
				return IsAncestorOf(cur->children[0].get(), target) &&
					   SubplanNonThrowingOutsideTargets(cur->children[1].get(), skip_targets) &&
					   PathFromLcaIsUnconditionallyExecuted(cur->children[0].get(), target, skip_targets);
			}
			if (join->join_type == JOIN_RIGHT)
			{
				return IsAncestorOf(cur->children[1].get(), target) &&
					   SubplanNonThrowingOutsideTargets(cur->children[0].get(), skip_targets) &&
					   PathFromLcaIsUnconditionallyExecuted(cur->children[1].get(), target, skip_targets);
			}
			return false;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (cur->children.size() != 2)
				return false;
			for (const auto &ch : cur->children)
			{
				if (IsAncestorOf(ch.get(), target))
					return PathFromLcaIsUnconditionallyExecuted(ch.get(), target, skip_targets);
			}
			return false;
		default:
			return false;
	}
}

bool
RunOneCseRound(std::unique_ptr<LogicalOperator> &root, size_t &next_table_index)
{
	std::map<LogicalOperator *, SubtreeSignature> sigs;
	ComputeSubtreeSignatures(root.get(), sigs);

	std::map<std::string, std::vector<LogicalOperator *>> groups;
	for (auto &kv : sigs)
	{
		LogicalOperator *op = kv.first;
		const SubtreeSignature &sig = kv.second;
		if (!sig.eligible || !sig.has_join_or_agg)
			continue;
		if (op->estimated_cardinality > 2 * std::max<size_t>(1, sig.sum_base_scan_rows))
			continue;
		groups[sig.key].push_back(op);
	}

	std::string best_key;
	std::vector<LogicalOperator *> best_nodes;
	size_t best_score = 0;

	for (auto &kv : groups)
	{
		auto &nodes = kv.second;
		if (nodes.size() < 2)
			continue;
		std::vector<LogicalOperator *> disjoint;
		for (auto *n : nodes)
		{
			bool inside_another = false;
			for (auto *m : nodes)
			{
				if (m != n && IsAncestorOf(m, n))
				{
					inside_another = true;
					break;
				}
			}
			if (!inside_another)
				disjoint.push_back(n);
		}
		if (disjoint.size() < 2)
			continue;
		const auto &sig = sigs[disjoint[0]];
		if (!sig.has_agg)
		{
			std::set<const LogicalOperator *> skip_cand(disjoint.begin(), disjoint.end());
			std::set<BindingKey> cand_ext_refs;
			CollectReferencedBindingsOutside(root.get(), skip_cand, cand_ext_refs);
			std::set<std::pair<size_t, size_t>> cand_outputs;
			for (auto *occ : disjoint)
			{
				const auto &osig = sigs[occ];
				for (const auto &ref : cand_ext_refs)
				{
					auto it = osig.table_to_canon.find(ref.first);
					if (it != osig.table_to_canon.end())
						cand_outputs.insert({it->second, ref.second});
				}
			}
			uint64_t est_row_bytes = 16;
			for (const auto &co : cand_outputs)
			{
				uint64_t col_bytes = 8;
				auto git = sig.canon_to_get.find(co.first);
				if (git != sig.canon_to_get.end() && git->second != nullptr &&
					co.second < git->second->output_types.size())
				{
					const auto ltype = git->second->output_types[co.second].logical_type;
					if (ltype.IsStringLike() ||
						ltype.physical_type == core::PhysicalType::VAR_BYTES)
					{
						col_bytes = 64;
					}
				}
				est_row_bytes += col_bytes;
			}
			const uint64_t est_mat_bytes =
				static_cast<uint64_t>(disjoint[0]->estimated_cardinality) * est_row_bytes;
			static constexpr uint64_t kMaxJoinOnlyCseMaterializeBytes =
				32ULL * 1024ULL * 1024ULL;
			if (est_mat_bytes > kMaxJoinOnlyCseMaterializeBytes ||
				disjoint[0]->estimated_cardinality > 1000000ULL ||
				(sig.sum_base_scan_rows > 10000000ULL &&
				 disjoint[0]->estimated_cardinality > 100000ULL))
			{
				continue;
			}
		}
		const size_t score =
			sig.sum_base_scan_rows * (disjoint.size() - 1) * 1000 + sig.key.size();
		if (score > best_score)
		{
			best_score = score;
			best_key = kv.first;
			best_nodes = std::move(disjoint);
		}
	}

	if (best_nodes.size() < 2)
		return false;

	auto *lca_slot = FindLCASlot(root, best_nodes);
	if (!lca_slot || !*lca_slot)
		return false;
	for (auto *n : best_nodes)
	{
		if (n == lca_slot->get())
			return false;
	}
	std::set<const LogicalOperator *> skip_all(best_nodes.begin(), best_nodes.end());
	if (!IsSubplanGuaranteedNonThrowing(
			best_nodes[0],
			/*allow_single_join_if_at_most_one=*/true,
			/*allow_setop_and_cte=*/true))
	{
		bool any_unconditional = false;
		for (auto *n : best_nodes)
		{
			if (PathFromLcaIsUnconditionallyExecuted(lca_slot->get(), n, skip_all))
			{
				any_unconditional = true;
				break;
			}
		}
		if (!any_unconditional)
			return false;
	}

	std::set<BindingKey> ext_refs;
	CollectReferencedBindingsOutside(root.get(), skip_all, ext_refs);

	std::vector<std::pair<size_t, size_t>> canonical_outputs;
	std::set<std::pair<size_t, size_t>> canonical_seen;
	for (auto *occ : best_nodes)
	{
		const auto &sig = sigs[occ];
		for (const auto &ref : ext_refs)
		{
			auto it = sig.table_to_canon.find(ref.first);
			if (it != sig.table_to_canon.end())
			{
				std::pair<size_t, size_t> ckey{it->second, ref.second};
				if (canonical_seen.insert(ckey).second)
					canonical_outputs.push_back(ckey);
			}
		}
	}
	if (canonical_outputs.empty())
		return false;

	LogicalOperator *producer_node = best_nodes[0];
	const auto &prod_sig = sigs[producer_node];
	for (size_t k = 1; k < best_nodes.size(); ++k)
	{
		const auto &other_sig = sigs[best_nodes[k]];
		for (const auto &kv : other_sig.canon_to_get)
		{
			auto pit = prod_sig.canon_to_get.find(kv.first);
			if (pit != prod_sig.canon_to_get.end() && pit->second != nullptr &&
				kv.second != nullptr)
			{
				for (const auto proj_col : kv.second->projected_columns)
					EnsureProjectedColumn(*pit->second, proj_col);
			}
		}
	}
	for (const auto &co : canonical_outputs)
	{
		auto pit = prod_sig.canon_to_get.find(co.first);
		if (pit != prod_sig.canon_to_get.end() && pit->second != nullptr)
			EnsureProjectedColumn(*pit->second, ProjectionIndex{co.second});
	}

	const TableIndex cte_idx{++next_table_index};
	const std::string cte_name = "cte_cse_" + std::to_string(cte_idx.index);

	std::vector<ColumnBinding> cte_output_bindings;
	std::vector<std::string> cte_output_names;
	cte_output_bindings.reserve(canonical_outputs.size());
	cte_output_names.reserve(canonical_outputs.size());
	for (size_t i = 0; i < canonical_outputs.size(); ++i)
	{
		const size_t actual_tidx = prod_sig.canon_to_table[canonical_outputs[i].first];
		cte_output_bindings.push_back(
			ColumnBinding{TableIndex{actual_tidx}, ProjectionIndex{canonical_outputs[i].second}});
		cte_output_names.push_back("c" + std::to_string(i));
	}

	const size_t producer_card = producer_node->estimated_cardinality;

	std::vector<std::unique_ptr<LogicalOperator> *> occ_slots;
	occ_slots.reserve(best_nodes.size());
	for (auto *occ : best_nodes)
	{
		auto *slot = FindSlotForPointer(*lca_slot, occ);
		if (!slot)
			return false;
		occ_slots.push_back(slot);
	}

	std::unique_ptr<LogicalOperator> producer_owned = std::move(*occ_slots[0]);

	std::map<BindingKey, ColumnBinding> combined_rewrite_map;
	for (size_t k = 0; k < best_nodes.size(); ++k)
	{
		const TableIndex scan_idx{++next_table_index};
		const auto &occ_sig = sigs[best_nodes[k]];
		for (size_t pos = 0; pos < canonical_outputs.size(); ++pos)
		{
			const size_t actual_tidx = occ_sig.canon_to_table[canonical_outputs[pos].first];
			combined_rewrite_map[{actual_tidx, canonical_outputs[pos].second}] =
				ColumnBinding{scan_idx, ProjectionIndex{pos}};
		}
		auto scan = std::make_unique<LogicalCTERef>(scan_idx, cte_idx, cte_name);
		scan->output_names = cte_output_names;
		scan->estimated_cardinality = producer_card;
		*occ_slots[k] = std::move(scan);
	}

	auto cte = std::make_unique<LogicalMaterializedCTE>(cte_idx, cte_name);
	cte->output_bindings = std::move(cte_output_bindings);
	cte->output_names = std::move(cte_output_names);
	cte->estimated_cardinality = (*lca_slot)->estimated_cardinality;
	LogicalOperator *producer_raw = producer_owned.get();
	LogicalOperator *cte_raw = cte.get();
	cte->children.push_back(std::move(producer_owned));
	cte->children.push_back(std::move(*lca_slot));
	*lca_slot = std::move(cte);

	RemapPlanColumnBindings(root.get(), combined_rewrite_map, producer_raw, cte_raw);
	return true;
}

}  // namespace

OptimizerPass
CommonSubplanElimination::Pass() const
{
	return OptimizerPass::COMMON_SUBPLAN_ELIMINATION;
}

std::unique_ptr<LogicalOperator>
CommonSubplanElimination::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	return RunTableAllocatingSubtreeRewrite(
		std::move(plan),
		shared_next_table_index_,
		[](std::unique_ptr<LogicalOperator> &sub, size_t &next_table_index) {
			for (int round = 0; round < 8; ++round)
			{
				if (!RunOneCseRound(sub, next_table_index))
					break;
			}
		});
}

}  // namespace yaap
