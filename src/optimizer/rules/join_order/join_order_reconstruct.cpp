#include "optimizer/rules/join_order/join_order_reconstruct.hpp"

#include "functions/function_registry.hpp"
#include "optimizer/analysis/binding_analysis.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rules/join_order/join_order_plan_node.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace yaap {

namespace {

std::unique_ptr<LogicalOperator>
PushResidualFilters(std::unique_ptr<LogicalOperator> node,
					std::vector<std::unique_ptr<Expression>> filters)
{
	if (filters.empty()) {
		return node;
	}
	auto filter = std::make_unique<LogicalFilter>();
	filter->expressions = std::move(filters);
	filter->children.push_back(std::move(node));
	return filter;
}

bool
TryExtractColumnEquality(Expression *expression, ColumnBinding &left, ColumnBinding &right)
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION) {
		return false;
	}
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (function->function_name != "=" || function->children.size() != 2 ||
		!CanPropagateNativeEquality(function)) {
		return false;
	}
	if (function->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
		function->children[1]->type != ExpressionType::BOUND_COLUMN_REF) {
		return false;
	}
	left = static_cast<BoundColumnRefExpression *>(function->children[0].get())->binding;
	right = static_cast<BoundColumnRefExpression *>(function->children[1].get())->binding;
	return true;
}

struct EqualitySet {
	std::map<ColumnBindingKey, ColumnBindingKey> parent;

	void Ensure(ColumnBindingKey key)
	{
		if (parent.find(key) == parent.end()) {
			parent[key] = key;
		}
	}

	ColumnBindingKey Find(ColumnBindingKey key)
	{
		Ensure(key);
		auto it = parent.find(key);
		if (it->second == key) {
			return key;
		}
		it->second = Find(it->second);
		return it->second;
	}

	bool Union(ColumnBindingKey left, ColumnBindingKey right)
	{
		left = Find(left);
		right = Find(right);
		if (left == right) {
			return false;
		}
		parent[right] = left;
		return true;
	}
};

void
CollectSubtreeEqualities(LogicalOperator *op, EqualitySet &equalities)
{
	if (!op) {
		return;
	}

	if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
		auto *filter = static_cast<LogicalFilter *>(op);
		for (const auto &expression : filter->expressions) {
			ColumnBinding left;
			ColumnBinding right;
			if (TryExtractColumnEquality(expression.get(), left, right)) {
				equalities.Union(MakeColumnBindingKey(left), MakeColumnBindingKey(right));
			}
		}
	} else if (op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
			   op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
			   op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) {
		auto *join = static_cast<LogicalComparisonJoin *>(op);
		if (!join->dependent && join->join_type == JOIN_INNER) {
			for (const auto &expression : join->conditions) {
				ColumnBinding left;
				ColumnBinding right;
				if (TryExtractColumnEquality(expression.get(), left, right)) {
					equalities.Union(MakeColumnBindingKey(left), MakeColumnBindingKey(right));
				}
			}
		}
	}

	for (const auto &child : op->children) {
		CollectSubtreeEqualities(child.get(), equalities);
	}
}

std::vector<const JoinOrderFilterInfo *>
PruneRedundantInnerJoinFilters(
	const std::vector<const JoinOrderFilterInfo *> &join_filters,
	LogicalOperator *left,
	LogicalOperator *right)
{
	EqualitySet equalities;
	CollectSubtreeEqualities(left, equalities);
	CollectSubtreeEqualities(right, equalities);

	std::vector<const JoinOrderFilterInfo *> pruned;
	pruned.reserve(join_filters.size());
	for (const auto *filter : join_filters) {
		ColumnBinding left_binding;
		ColumnBinding right_binding;
		if (!TryExtractColumnEquality(filter->condition.expression.get(), left_binding, right_binding)) {
			pruned.push_back(filter);
			continue;
		}
		if (equalities.Union(MakeColumnBindingKey(left_binding), MakeColumnBindingKey(right_binding))) {
			pruned.push_back(filter);
		}
	}
	return pruned;
}

bool
TryFlipComparisonOperator(const std::string &op,
						  std::string &out_flipped_op,
						  core::CmpKind &out_flipped_kind)
{
	if (op == "=") {
		out_flipped_op = "=";
		out_flipped_kind = core::CmpKind::EQ;
		return true;
	}
	if (op == "==") {
		out_flipped_op = "==";
		out_flipped_kind = core::CmpKind::EQ;
		return true;
	}
	if (op == "<>") {
		out_flipped_op = "<>";
		out_flipped_kind = core::CmpKind::NE;
		return true;
	}
	if (op == "!=") {
		out_flipped_op = "!=";
		out_flipped_kind = core::CmpKind::NE;
		return true;
	}
	if (op == "<") {
		out_flipped_op = ">";
		out_flipped_kind = core::CmpKind::GT;
		return true;
	}
	if (op == "<=") {
		out_flipped_op = ">=";
		out_flipped_kind = core::CmpKind::GE;
		return true;
	}
	if (op == ">") {
		out_flipped_op = "<";
		out_flipped_kind = core::CmpKind::LT;
		return true;
	}
	if (op == ">=") {
		out_flipped_op = "<=";
		out_flipped_kind = core::CmpKind::LE;
		return true;
	}
	return false;
}

bool
AllRefsInTableSet(const std::set<size_t> &refs, const std::set<size_t> &table_set)
{
	if (refs.empty()) {
		return false;
	}
	for (size_t t : refs) {
		if (table_set.find(t) == table_set.end()) {
			return false;
		}
	}
	return true;
}

void
OrientJoinConditionExpr(Expression *expr,
						const std::set<size_t> &left_tables,
						const std::set<size_t> &right_tables,
						bool fallback_invert)
{
	if (!expr) {
		return;
	}
	if (expr->type == ExpressionType::BOUND_CONJUNCTION) {
		auto *conj = static_cast<BoundConjunctionExpression *>(expr);
		if (conj->conjunction_kind == ConjunctionKind::AND) {
			for (auto &ch : conj->children) {
				OrientJoinConditionExpr(ch.get(), left_tables, right_tables, fallback_invert);
			}
		}
		return;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION) {
		return;
	}
	auto *fn = static_cast<BoundFunctionExpression *>(expr);
	if (fn->children.size() != 2 || !fn->children[0] || !fn->children[1]) {
		return;
	}

	bool should_invert = fallback_invert;
	if (!left_tables.empty() || !right_tables.empty()) {
		std::set<size_t> lhs_refs;
		std::set<size_t> rhs_refs;
		CollectReferencedTables(fn->children[0].get(), lhs_refs);
		CollectReferencedTables(fn->children[1].get(), rhs_refs);
		if (!lhs_refs.empty() && !rhs_refs.empty()) {
			if (AllRefsInTableSet(lhs_refs, left_tables) &&
				AllRefsInTableSet(rhs_refs, right_tables)) {
				should_invert = false;
			} else if (AllRefsInTableSet(lhs_refs, right_tables) &&
					   AllRefsInTableSet(rhs_refs, left_tables)) {
				should_invert = true;
			} else {
				should_invert = false;
			}
		} else {
			should_invert = false;
		}
	}

	if (!should_invert) {
		return;
	}

	std::string flipped_op;
	core::CmpKind flipped_kind = core::CmpKind::EQ;
	if (!TryFlipComparisonOperator(fn->function_name, flipped_op, flipped_kind)) {
		return;
	}

	if (!fn->bound_fn.IsValid()) {
		std::swap(fn->children[0], fn->children[1]);
		fn->function_name = std::move(flipped_op);
		return;
	}

	if (fn->bound_fn.IsNative() &&
		fn->bound_fn.bind_data.kind == core::BindDataKind::CMP) {
		std::vector<core::LogicalType> swapped_args = fn->bound_fn.signature.arg_types;
		if (swapped_args.size() == 2) {
			std::swap(swapped_args[0], swapped_args[1]);
		}
		bool found = false;
		auto resolved = core::FunctionRegistry::Instance().ResolveOverload(
			flipped_op,
			swapped_args,
			fn->bound_fn.signature.return_type,
			core::KernelBindData::Cmp(flipped_kind),
			&found);
		if (found) {
			resolved.properties = fn->bound_fn.properties;
			std::swap(fn->children[0], fn->children[1]);
			fn->function_name = std::move(flipped_op);
			fn->bound_fn = std::move(resolved);
			return;
		}
		if (fn->bound_fn.signature.arg_types.size() == 2 &&
			fn->bound_fn.signature.arg_types[0].ExactEquals(
				fn->bound_fn.signature.arg_types[1])) {
			std::swap(fn->children[0], fn->children[1]);
			fn->bound_fn.signature.name = flipped_op;
			fn->function_name = std::move(flipped_op);
			fn->bound_fn.bind_data = core::KernelBindData::Cmp(flipped_kind);
			return;
		}
		return;
	}

	if (fn->bound_fn.IsHost() &&
		(fn->function_name == "=" || fn->function_name == "<>" || fn->function_name == "!=") &&
		fn->bound_fn.signature.arg_types.size() == 2 &&
		fn->bound_fn.signature.arg_types[0].ExactEquals(fn->bound_fn.signature.arg_types[1])) {
		std::swap(fn->children[0], fn->children[1]);
		return;
	}
}

}  // namespace

JoinOrderReconstructor::JoinOrderReconstructor(const JoinOrderQueryGraphManager &query_graph_manager)
	: query_graph_manager_(query_graph_manager)
{
}

std::unique_ptr<LogicalOperator>
JoinOrderReconstructor::Reconstruct(
	uint64_t mask,
	const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>> &plans,
	std::vector<JoinOrderJoinRelation> &relations,
	const std::vector<JoinOrderJoinCondition> &conditions) const
{
	auto result = GenerateJoins(mask, plans, relations, conditions);
	return std::move(result.op);
}

JoinOrderGenerateRelation
JoinOrderReconstructor::GenerateJoins(
	uint64_t mask,
	const std::map<uint64_t, std::unique_ptr<JoinOrderDPJoinNode>> &plans,
	std::vector<JoinOrderJoinRelation> &relations,
	const std::vector<JoinOrderJoinCondition> &conditions) const
{
	if ((mask & (mask - 1)) == 0) {
		size_t relation_idx = 0;
		while (((uint64_t{1} << relation_idx) & mask) == 0) {
			relation_idx++;
		}
		const auto entry = plans.find(mask);
		if (entry == plans.end()) {
			throw std::runtime_error("Join order reconstruction missing leaf DP node");
		}
		return {&entry->second->set, std::move(relations[relation_idx].plan)};
	}

	const auto entry = plans.find(mask);
	if (entry == plans.end()) {
		throw std::runtime_error("Join order reconstruction missing DP node");
	}

	const auto &node = *entry->second;
	if (node.is_leaf) {
		throw std::runtime_error("Leaf join node should have been handled by mask cardinality check");
	}

	auto left = GenerateJoins(node.left_set.mask, plans, relations, conditions);
	auto right = GenerateJoins(node.right_set.mask, plans, relations, conditions);

	std::vector<const JoinOrderFilterInfo *> join_filters;
	std::vector<const JoinOrderFilterInfo *> residual_filters;
	CollectNodeFilters(node, mask, join_filters, residual_filters);
	const auto *primary_filter = ChoosePrimaryJoinFilter(join_filters);
	int join_type = primary_filter ? primary_filter->join_type : 0;
	bool invert_result = primary_filter ? primary_filter->invert_result : false;
	auto result_op = MakeJoinNode(node, std::move(left), std::move(right),
								  std::move(join_filters), std::move(residual_filters), join_type);
	if (result_op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
		static_cast<LogicalComparisonJoin *>(result_op.get())->invert_result = invert_result;
	}
	return {&node.set, std::move(result_op)};
}

void
JoinOrderReconstructor::CollectNodeFilters(
	const JoinOrderDPJoinNode &node,
	uint64_t mask,
	std::vector<const JoinOrderFilterInfo *> &join_filters,
	std::vector<const JoinOrderFilterInfo *> &residual_filters) const
{
	std::set<size_t> used_filter_indexes;
	std::set<const JoinOrderJoinCondition *> used_conditions;
	auto try_accept_filter = [&](const JoinOrderFilterInfo &filter) {
		if (used_filter_indexes.find(filter.filter_index) != used_filter_indexes.end()) {
			return;
		}
		if (used_conditions.find(&filter.condition) != used_conditions.end()) {
			return;
		}
		if (!FilterBelongsToNode(filter, node, mask)) {
			return;
		}
		used_filter_indexes.insert(filter.filter_index);
		used_conditions.insert(&filter.condition);
		if (filter.from_residual_predicate) {
			residual_filters.push_back(&filter);
		} else {
			join_filters.push_back(&filter);
		}
	};

	if (!node.connections.empty()) {
		for (const auto *conn : node.connections) {
			if (!conn) {
				continue;
			}
			for (const auto *filter : conn->filters) {
				if (filter) {
					try_accept_filter(*filter);
				}
			}
		}
	} else if (node.info) {
		for (const auto *filter : node.info->filters) {
			if (filter) {
				try_accept_filter(*filter);
			}
		}
	}

	for (const auto &filter_info_ptr : query_graph_manager_.GetFilterInfos()) {
		if (filter_info_ptr) {
			try_accept_filter(*filter_info_ptr);
		}
	}
}

bool
JoinOrderReconstructor::FilterBelongsToNode(const JoinOrderFilterInfo &filter,
											const JoinOrderDPJoinNode &node,
											uint64_t mask) const
{
	uint64_t filter_mask = filter.left_set.mask | filter.right_set.mask;
	if (!IsMaskSubset(filter_mask, mask)) {
		return false;
	}
	if (IsMaskSubset(filter_mask, node.left_set.mask) ||
		IsMaskSubset(filter_mask, node.right_set.mask)) {
		return false;
	}
	if (IsSemiOrAntiJoinType(filter.join_type)) {
		const bool forward_ok =
			IsMaskSubset(filter.left_set.mask, node.left_set.mask) &&
			node.right_set.mask == filter.right_set.mask;
		const bool reverse_ok =
			node.left_set.mask == filter.right_set.mask &&
			IsMaskSubset(filter.left_set.mask, node.right_set.mask);
		return forward_ok || reverse_ok;
	}
	return true;
}

std::unique_ptr<LogicalOperator>
JoinOrderReconstructor::MakeJoinNode(
	const JoinOrderDPJoinNode &node,
	JoinOrderGenerateRelation left,
	JoinOrderGenerateRelation right,
	std::vector<const JoinOrderFilterInfo *> join_filters,
	std::vector<const JoinOrderFilterInfo *> residual_filters,
	int join_type) const
{
	const auto *primary_filter = ChoosePrimaryJoinFilter(join_filters);
	bool swap_children = false;
	if (primary_filter) {
		join_type = primary_filter->join_type;
		for (const auto *filter : join_filters) {
			if (!filter) {
				continue;
			}
			if (filter->join_type != join_type ||
				filter->invert_result != primary_filter->invert_result ||
				(IsSemiOrAntiJoinType(join_type) &&
				 filter->condition.semi_group_id != primary_filter->condition.semi_group_id)) {
				throw UnsupportedQueryException(
					"Unsupported query shape: heterogeneous join types in reconstructed DP join node");
			}
		}
	}
	if (primary_filter && IsSemiOrAntiJoinType(join_type)) {
		swap_children = IsInvertedFilter(*primary_filter, *left.set, *right.set);
	}
	if (swap_children) {
		std::swap(left, right);
	}
	if (join_type == JOIN_INNER) {
		join_filters = PruneRedundantInnerJoinFilters(join_filters, left.op.get(), right.op.get());
	}

	std::set<size_t> left_tables;
	std::set<size_t> right_tables;
	if (join_type != JOIN_INNER) {
		CollectOutputTables(left.op.get(), left_tables);
		CollectOutputTables(right.op.get(), right_tables);
	}

	std::vector<std::unique_ptr<Expression>> join_conditions;
	join_conditions.reserve(join_filters.size() + residual_filters.size());
	for (const auto *filter : join_filters) {
		auto cloned = filter->condition.expression ? filter->condition.expression->Copy() : nullptr;
		if (join_type != JOIN_INNER && cloned) {
			OrientJoinConditionExpr(
				cloned.get(),
				left_tables,
				right_tables,
				IsInvertedFilter(*filter, *left.set, *right.set));
		}
		join_conditions.push_back(std::move(cloned));
	}

	if (!join_conditions.empty()) {
		auto join = std::make_unique<LogicalComparisonJoin>(join_type);
		join->conditions = std::move(join_conditions);
		join->children.push_back(std::move(left.op));
		join->children.push_back(std::move(right.op));
		join->estimated_cardinality = node.cardinality;
		if (IsSemiOrAntiJoinType(join_type)) {
			join->estimated_cardinality = std::min(join->estimated_cardinality, join->children[0]->estimated_cardinality);
		}
		std::vector<std::unique_ptr<Expression>> residual_conditions;
		residual_conditions.reserve(residual_filters.size());
		for (const auto *residual : residual_filters) {
			residual_conditions.push_back(
				residual->condition.expression ? residual->condition.expression->Copy() : nullptr);
		}
		return PushResidualFilters(std::move(join), std::move(residual_conditions));
	}

	auto cross_product = std::make_unique<LogicalCrossProduct>();
	cross_product->children.push_back(std::move(left.op));
	cross_product->children.push_back(std::move(right.op));
	cross_product->estimated_cardinality = node.cardinality;
	std::vector<std::unique_ptr<Expression>> residual_conditions;
	residual_conditions.reserve(residual_filters.size());
	for (const auto *residual : residual_filters) {
		residual_conditions.push_back(
			residual->condition.expression ? residual->condition.expression->Copy() : nullptr);
	}
	return PushResidualFilters(std::move(cross_product), std::move(residual_conditions));
}

const JoinOrderFilterInfo *
JoinOrderReconstructor::ChoosePrimaryJoinFilter(
	const std::vector<const JoinOrderFilterInfo *> &join_filters) const
{
	if (join_filters.empty()) {
		return nullptr;
	}
	for (const auto *filter : join_filters) {
		if (filter->join_type == JOIN_INNER) {
			return filter;
		}
	}
	return join_filters.front();
}

bool
JoinOrderReconstructor::IsInvertedFilter(const JoinOrderFilterInfo &filter,
										 const JoinOrderRelationSet &left_set,
										 const JoinOrderRelationSet &right_set) const
{
	return !(JoinOrderRelationSet::IsSubset(left_set, filter.left_set) &&
			 JoinOrderRelationSet::IsSubset(right_set, filter.right_set));
}

std::unique_ptr<Expression>
JoinOrderReconstructor::CloneOrientedFilter(
	const JoinOrderFilterInfo &filter,
	const JoinOrderRelationSet &left_set,
	const JoinOrderRelationSet &right_set) const
{
	bool invert = IsInvertedFilter(filter, left_set, right_set);
	auto clone = filter.condition.expression ? filter.condition.expression->Copy() : nullptr;
	if (!invert || !clone) {
		return clone;
	}
	OrientJoinConditionExpr(clone.get(), {}, {}, /*fallback_invert=*/true);
	return clone;
}

}  // namespace yaap
