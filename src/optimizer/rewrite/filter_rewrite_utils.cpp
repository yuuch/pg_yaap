#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/logical_operator.hpp"

#include <limits>
#include <set>
#include <utility>

namespace yaap {

namespace {

bool
IsProjectionExpressionPushdownSafe(const Expression *expression)
{
	if (!expression)
		return false;
	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		default:
			return false;
	}
}

void
FlattenDisjuncts(std::unique_ptr<Expression> expression,
				 std::vector<std::unique_ptr<Expression>> &out)
{
	if (!expression)
		return;
	if (expression->type == ExpressionType::BOUND_CONJUNCTION &&
		static_cast<BoundConjunctionExpression *>(expression.get())->conjunction_kind ==
			ConjunctionKind::OR)
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(expression.get());
		for (auto &child : conj->children)
			FlattenDisjuncts(std::move(child), out);
		return;
	}
	out.push_back(std::move(expression));
}

void
FlattenRawConjuncts(std::unique_ptr<Expression> expression,
					std::vector<std::unique_ptr<Expression>> &out)
{
	if (!expression)
		return;
	if (expression->type == ExpressionType::BOUND_CONJUNCTION &&
		static_cast<BoundConjunctionExpression *>(expression.get())->conjunction_kind ==
			ConjunctionKind::AND)
	{
		auto *conj = static_cast<BoundConjunctionExpression *>(expression.get());
		for (auto &child : conj->children)
			FlattenRawConjuncts(std::move(child), out);
		return;
	}
	out.push_back(std::move(expression));
}

void
AppendConjuncts(std::unique_ptr<Expression> expression,
				std::vector<std::unique_ptr<Expression>> &output)
{
	if (!expression)
		return;
	if (expression->type != ExpressionType::BOUND_CONJUNCTION)
	{
		output.push_back(std::move(expression));
		return;
	}

	auto *conjunction = static_cast<BoundConjunctionExpression *>(expression.get());
	if (conjunction->conjunction_kind == ConjunctionKind::AND)
	{
		for (auto &child : conjunction->children)
			AppendConjuncts(std::move(child), output);
		return;
	}

	if (conjunction->conjunction_kind == ConjunctionKind::OR &&
		conjunction->children.size() >= 2)
	{
		/*
		 * Factor common AND-conjuncts out of OR branches using collision-safe
		 * semantic expression identity (ExprIdentitySet backed by Expression::Equals):
		 *   (X AND A) OR (X AND B) -> X AND (A OR B)
		 */
		std::vector<std::unique_ptr<Expression>> branches;
		FlattenDisjuncts(std::move(expression), branches);
		if (branches.size() >= 2)
		{
			std::vector<std::vector<std::unique_ptr<Expression>>> branch_conjuncts(branches.size());
			std::vector<ExprIdentitySet> branch_sets(branches.size());
			for (size_t i = 0; i < branches.size(); ++i)
			{
				FlattenRawConjuncts(std::move(branches[i]), branch_conjuncts[i]);
				for (const auto &c : branch_conjuncts[i])
					branch_sets[i].insert(c.get());
			}

			ExprIdentitySet common_set;
			for (const Expression *cand : branch_sets[0])
			{
				bool in_all = true;
				for (size_t i = 1; i < branch_sets.size(); ++i)
				{
					if (branch_sets[i].find(cand) == branch_sets[i].end())
					{
						in_all = false;
						break;
					}
				}
				if (in_all)
					common_set.insert(cand);
			}

			if (!common_set.empty())
			{
				/* Pre-classify before moving any unique_ptr so raw pointers stay valid. */
				std::vector<std::vector<uint8_t>> action(branch_conjuncts.size());
				ExprIdentitySet emitted_common;
				for (size_t i = 0; i < branch_conjuncts.size(); ++i)
				{
					action[i].resize(branch_conjuncts[i].size(), 0u);
					for (size_t j = 0; j < branch_conjuncts[i].size(); ++j)
					{
						const Expression *ptr = branch_conjuncts[i][j].get();
						if (common_set.find(ptr) != common_set.end())
							action[i][j] = emitted_common.insert(ptr).second ? 2u : 1u;
					}
				}
				branch_sets.clear();
				common_set.clear();
				emitted_common.clear();

				bool any_branch_empty = false;
				std::vector<std::unique_ptr<Expression>> residual_branches;
				for (size_t i = 0; i < branch_conjuncts.size(); ++i)
				{
					std::vector<std::unique_ptr<Expression>> rem;
					for (size_t j = 0; j < branch_conjuncts[i].size(); ++j)
					{
						if (action[i][j] == 2u)
							AppendConjuncts(std::move(branch_conjuncts[i][j]), output);
						else if (action[i][j] == 0u)
							rem.push_back(std::move(branch_conjuncts[i][j]));
					}
					if (rem.empty())
					{
						any_branch_empty = true;
					}
					else if (rem.size() == 1)
					{
						residual_branches.push_back(std::move(rem[0]));
					}
					else
					{
						auto and_node =
							std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
						and_node->children = std::move(rem);
						residual_branches.push_back(std::move(and_node));
					}
				}
				if (!any_branch_empty && !residual_branches.empty())
				{
					if (residual_branches.size() == 1)
					{
						AppendConjuncts(std::move(residual_branches[0]), output);
					}
					else
					{
						auto or_node =
							std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
						or_node->children = std::move(residual_branches);
						output.push_back(std::move(or_node));
					}
				}
				return;
			}

			branch_sets.clear();
			auto rebuilt_or = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
			for (size_t i = 0; i < branch_conjuncts.size(); ++i)
			{
				if (branch_conjuncts[i].size() == 1)
				{
					rebuilt_or->children.push_back(std::move(branch_conjuncts[i][0]));
				}
				else
				{
					auto and_node =
						std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
					and_node->children = std::move(branch_conjuncts[i]);
					rebuilt_or->children.push_back(std::move(and_node));
				}
			}
			output.push_back(std::move(rebuilt_or));
			return;
		}
		if (branches.size() == 1)
			AppendConjuncts(std::move(branches[0]), output);
		return;
	}

	output.push_back(std::move(expression));
}

bool
HasExactPartitionValueIdentity(const core::LogicalType &t) noexcept
{
	switch (t.id)
	{
		case core::LogicalTypeId::BOOLEAN:
		case core::LogicalTypeId::CHAR1:
		case core::LogicalTypeId::TINYINT:
		case core::LogicalTypeId::SMALLINT:
		case core::LogicalTypeId::INTEGER:
		case core::LogicalTypeId::BIGINT:
		case core::LogicalTypeId::HUGEINT:
		case core::LogicalTypeId::UINTEGER:
		case core::LogicalTypeId::DATE:
		case core::LogicalTypeId::TIME:
		case core::LogicalTypeId::TIMESTAMP:
		case core::LogicalTypeId::TIMESTAMPTZ:
		case core::LogicalTypeId::UUID:
		case core::LogicalTypeId::VARBINARY:
			return true;
		case core::LogicalTypeId::DECIMAL:
			return !t.IsUnconstrainedDecimal();
		case core::LogicalTypeId::VARCHAR:
			return t.SupportsByteHashEq() && !t.TrimsTrailingSpaces();
		default:
			return false;
	}
}

bool
CheckWindowPartitionFilterExpr(const Expression *expr,
							   const std::set<BindingKey> &allowed_partition_cols,
							   bool &saw_column_ref)
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expr);
			if (!HasExactPartitionValueIdentity(col->return_type))
				return false;
			if (allowed_partition_cols.find(ToBindingKey(col->binding)) ==
				allowed_partition_cols.end())
			{
				return false;
			}
			saw_column_ref = true;
			return true;
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr ||
				!fn->bound_fn.properties.deterministic)
			{
				return false;
			}
			for (const auto &ch : fn->children)
			{
				if (!CheckWindowPartitionFilterExpr(ch.get(), allowed_partition_cols, saw_column_ref))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (!cast->bound_fn.properties.deterministic)
				return false;
			return CheckWindowPartitionFilterExpr(
				cast->child.get(), allowed_partition_cols, saw_column_ref);
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			for (const auto &ch : conj->children)
			{
				if (!CheckWindowPartitionFilterExpr(ch.get(), allowed_partition_cols, saw_column_ref))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!CheckWindowPartitionFilterExpr(
						chk.when_expr.get(), allowed_partition_cols, saw_column_ref) ||
					!CheckWindowPartitionFilterExpr(
						chk.then_expr.get(), allowed_partition_cols, saw_column_ref))
				{
					return false;
				}
			}
			return !c->else_expr ||
				   CheckWindowPartitionFilterExpr(
					   c->else_expr.get(), allowed_partition_cols, saw_column_ref);
		}
		default:
			return false;
	}
}

}  // namespace

void
AppendUniqueFilter(std::vector<std::unique_ptr<Expression>> &filters,
				   std::unique_ptr<Expression> expression)
{
	if (!expression)
		return;
	for (const auto &existing : filters)
	{
		if (existing && existing->Equals(*expression))
			return;
	}
	filters.push_back(std::move(expression));
}

void
SplitConjunctionList(std::vector<std::unique_ptr<Expression>> &expressions)
{
	std::vector<std::unique_ptr<Expression>> split;
	for (auto &expression : expressions)
		AppendConjuncts(std::move(expression), split);
	expressions = std::move(split);
}

std::unique_ptr<LogicalOperator>
MakeFilterNode(std::unique_ptr<LogicalOperator> child,
			   std::vector<std::unique_ptr<Expression>> expressions)
{
	if (!child || expressions.empty())
		return child;

	auto filter = std::make_unique<LogicalFilter>();
	filter->expressions = std::move(expressions);
	filter->estimated_cardinality = child->estimated_cardinality;
	filter->children.push_back(std::move(child));
	return filter;
}

bool
CanRewriteProjectionFilter(const Expression *expression,
						   const std::map<BindingKey, Expression *> &replacements)
{
	if (!expression)
		return false;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *column = static_cast<const BoundColumnRefExpression *>(expression);
			const auto it = replacements.find(ToBindingKey(column->binding));
			if (it == replacements.end())
				return true;
			return IsProjectionExpressionPushdownSafe(it->second);
		}
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_SQL_VALUE:
		case ExpressionType::BOUND_PARAM:
			return true;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			for (const auto &child : function->children)
			{
				if (!CanRewriteProjectionFilter(child.get(), replacements))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			for (const auto &child : conjunction->children)
			{
				if (!CanRewriteProjectionFilter(child.get(), replacements))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			for (const auto &chk : c->case_checks)
			{
				if (!CanRewriteProjectionFilter(chk.when_expr.get(), replacements) ||
					!CanRewriteProjectionFilter(chk.then_expr.get(), replacements))
				{
					return false;
				}
			}
			return !c->else_expr || CanRewriteProjectionFilter(c->else_expr.get(), replacements);
		}
		case ExpressionType::BOUND_CAST:
			return CanRewriteProjectionFilter(
				static_cast<const BoundCastExpression *>(expression)->child.get(), replacements);
		default:
			return false;
	}
}

bool
CanPushFilterThroughWindow(const Expression *expression, const LogicalWindow &window)
{
	if (!expression || window.partitions.empty())
		return false;

	std::set<BindingKey> allowed_partition_cols;
	for (const auto &part_expr : window.partitions)
	{
		if (!part_expr || part_expr->type != ExpressionType::BOUND_COLUMN_REF)
			continue;
		const auto *col = static_cast<const BoundColumnRefExpression *>(part_expr.get());
		if (HasExactPartitionValueIdentity(col->return_type))
			allowed_partition_cols.insert(ToBindingKey(col->binding));
	}
	if (allowed_partition_cols.empty())
		return false;

	bool saw_column_ref = false;
	if (!CheckWindowPartitionFilterExpr(expression, allowed_partition_cols, saw_column_ref))
		return false;
	return saw_column_ref;
}

std::unique_ptr<Expression>
TryDeriveRightFilterFromLeftConstant(
	const BoundFunctionExpression *fn,
	const std::map<BindingKey, const BoundConstantExpression *> &left_const_eqs,
	const std::set<size_t> &right_tables,
	const std::map<BindingKey, const BoundConstantExpression *> *right_const_eqs)
{
	if (!fn || fn->function_name != "=" || fn->children.size() != 2 ||
		!fn->children[0] || !fn->children[1] ||
		fn->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
		fn->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return nullptr;
	}
	if (fn->bound_fn.IsValid() && !fn->bound_fn.properties.deterministic)
		return nullptr;

	const auto *c0 = static_cast<const BoundColumnRefExpression *>(fn->children[0].get());
	const auto *c1 = static_cast<const BoundColumnRefExpression *>(fn->children[1].get());
	const BoundColumnRefExpression *lcol = nullptr;
	const BoundColumnRefExpression *rcol = nullptr;
	const BoundConstantExpression *con = nullptr;
	bool left_on_lhs = false;

	auto it0 = left_const_eqs.find(ToBindingKey(c0->binding));
	if (it0 != left_const_eqs.end() && right_tables.count(c1->binding.table_index.index))
	{
		lcol = c0;
		rcol = c1;
		con = it0->second;
		left_on_lhs = true;
	}
	else
	{
		auto it1 = left_const_eqs.find(ToBindingKey(c1->binding));
		if (it1 != left_const_eqs.end() && right_tables.count(c0->binding.table_index.index))
		{
			lcol = c1;
			rcol = c0;
			con = it1->second;
			left_on_lhs = false;
		}
	}
	if (!lcol || !rcol || !con)
		return nullptr;

	std::unique_ptr<BoundConstantExpression> typed_con;
	if (con->return_type == lcol->return_type &&
		con->return_type.StoragePhysicalType() == lcol->return_type.StoragePhysicalType() &&
		con->return_type.TrimsTrailingSpaces() == lcol->return_type.TrimsTrailingSpaces())
	{
		typed_con = con->Clone();
	}
	else if (con->return_type.IsIntegral() && lcol->return_type.IsIntegral() &&
			 con->return_type.id != core::LogicalTypeId::BOOLEAN &&
			 lcol->return_type.id != core::LogicalTypeId::BOOLEAN)
	{
		int64_t iv = 0;
		if (!TryParseStrictInt64(con->Text(), iv))
			return nullptr;
		if (lcol->return_type.id == core::LogicalTypeId::BIGINT)
		{
			typed_con = std::make_unique<BoundConstantExpression>(core::Value::Bigint(iv));
		}
		else if (lcol->return_type.id == core::LogicalTypeId::INTEGER &&
				 iv >= std::numeric_limits<int32_t>::min() &&
				 iv <= std::numeric_limits<int32_t>::max())
		{
			typed_con = std::make_unique<BoundConstantExpression>(
				core::Value::Integer(static_cast<int32_t>(iv)));
		}
		else if (lcol->return_type.id == core::LogicalTypeId::SMALLINT &&
				 iv >= std::numeric_limits<int16_t>::min() &&
				 iv <= std::numeric_limits<int16_t>::max())
		{
			typed_con = std::make_unique<BoundConstantExpression>(
				core::Value::Smallint(static_cast<int16_t>(iv)));
		}
		else
		{
			return nullptr;
		}
	}
	else
	{
		return nullptr;
	}

	if (lcol->return_type.IsStringLike() && !lcol->return_type.SupportsByteHashEq())
		return nullptr;
	if (right_const_eqs != nullptr)
	{
		auto rit = right_const_eqs->find(ToBindingKey(rcol->binding));
		if (rit != right_const_eqs->end() && rit->second &&
			rit->second->return_type == con->return_type &&
			rit->second->Text() == con->Text())
		{
			return nullptr;
		}
	}

	auto derived = fn->CloneHeader();
	auto rref = std::make_unique<BoundColumnRefExpression>(
		rcol->binding, rcol->table_name, rcol->column_name, rcol->return_type);
	if (left_on_lhs)
	{
		derived->children.push_back(std::move(typed_con));
		derived->children.push_back(std::move(rref));
	}
	else
	{
		derived->children.push_back(std::move(rref));
		derived->children.push_back(std::move(typed_con));
	}
	return derived;
}

void
FoldResidualInnerJoinFiltersInPlan(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan)
		return;
	for (auto &child : plan->children)
		FoldResidualInnerJoinFiltersInPlan(child);

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER ||
		plan->children.size() != 1 ||
		!plan->children[0])
	{
		return;
	}

	auto *filter = static_cast<LogicalFilter *>(plan.get());
	LogicalOperator *child = plan->children[0].get();
	if (child->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		child->children.size() == 2 &&
		child->children[0] &&
		child->children[1])
	{
		auto join = std::make_unique<LogicalComparisonJoin>(JOIN_INNER);
		join->estimated_cardinality = filter->estimated_cardinality;
		join->conditions = std::move(filter->expressions);
		join->children.push_back(std::move(child->children[0]));
		join->children.push_back(std::move(child->children[1]));
		plan = std::move(join);
		return;
	}

	if (child->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(child);
		if (join->join_type == JOIN_INNER && !join->dependent)
		{
			for (auto &expr : filter->expressions)
			{
				if (expr)
					join->conditions.push_back(std::move(expr));
			}
			join->estimated_cardinality = filter->estimated_cardinality;
			plan = std::move(plan->children[0]);
		}
	}
}

namespace {

bool
TryExtractNonNegativeConstInt64(const Expression *expr, int64_t &out_val) noexcept
{
	const Expression *inner = core::UnwrapLimitCoercionExpr(expr);
	if (!inner || inner->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *c = static_cast<const BoundConstantExpression *>(inner);
	if (c->IsNull() || !c->return_type.IsIntegral() || !c->val.HasInt64())
		return false;
	const int64_t v = c->val.GetInt64();
	if (v < 0)
		return false;
	out_val = v;
	return true;
}

}  // namespace

void
PushUnorderedLimitsThroughSingleJoins(std::unique_ptr<LogicalOperator> &plan)
{
	if (!plan)
		return;
	for (auto &child : plan->children)
		PushUnorderedLimitsThroughSingleJoins(child);

	if (plan->type != LogicalOperatorType::LOGICAL_LIMIT ||
		plan->children.size() != 1 || !plan->children[0])
	{
		return;
	}
	auto *limit = static_cast<LogicalLimit *>(plan.get());
	if (limit->limit_with_ties || !limit->limit_count)
		return;

	int64_t limit_k = 0;
	if (!TryExtractNonNegativeConstInt64(limit->limit_count.get(), limit_k) || limit_k <= 0)
		return;

	if (limit->limit_offset != nullptr)
	{
		int64_t off_v = -1;
		if (!TryExtractNonNegativeConstInt64(limit->limit_offset.get(), off_v) || off_v != 0)
			return;
	}

	/* Peel 1-to-1 row-preserving projections (excluding explicit one-time gates)
	 * and uncorrelated JOIN_SINGLE operators. An uncorrelated JOIN_SINGLE emits
	 * strictly 1 row per outer row (raising 21000 iff outer is non-empty and
	 * inner > 1 row), so for K >= 1 and offset == 0:
	 *   LIMIT K (Proj*(JOIN_SINGLE+(L, R_i))) === Proj*(JOIN_SINGLE+(LIMIT K(L), R_i))
	 * preserving both 0-row outer short-circuiting and streaming K-row bounds. */
	std::unique_ptr<LogicalOperator> *cursor = &plan->children[0];
	while (*cursor && (*cursor)->type == LogicalOperatorType::LOGICAL_PROJECTION)
	{
		const auto *proj = static_cast<const LogicalProjection *>(cursor->get());
		if (proj->guards.is_onetime_gate || proj->children.size() != 1 || !proj->children[0])
			return;
		cursor = &(*cursor)->children[0];
	}

	std::unique_ptr<LogicalOperator> *target_outer = nullptr;
	std::vector<LogicalOperator *> adjusted_ancestors;
	for (std::unique_ptr<LogicalOperator> *probe = &plan->children[0];
		 probe != cursor && *probe;
		 probe = &(*probe)->children[0])
	{
		adjusted_ancestors.push_back(probe->get());
	}
	while (*cursor && (*cursor)->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		auto *join = static_cast<LogicalComparisonJoin *>(cursor->get());
		if (join->join_type != JOIN_SINGLE || join->dependent ||
			!join->conditions.empty() ||
			join->children.size() != 2 || !join->children[0] || !join->children[1])
		{
			break;
		}
		adjusted_ancestors.push_back(join);
		target_outer = &join->children[0];
		cursor = &join->children[0];
	}
	if (target_outer == nullptr || !*target_outer)
		return;

	const size_t cap = static_cast<size_t>(limit_k);
	auto pushed_limit = std::make_unique<LogicalLimit>();
	pushed_limit->limit_count = limit->limit_count->Copy();
	pushed_limit->limit_offset = nullptr;
	pushed_limit->limit_with_ties = false;
	pushed_limit->estimated_cardinality =
		std::min((*target_outer)->estimated_cardinality, cap);
	pushed_limit->children.push_back(std::move(*target_outer));
	*target_outer = std::move(pushed_limit);

	for (LogicalOperator *anc : adjusted_ancestors)
		anc->estimated_cardinality = std::min(anc->estimated_cardinality, cap);

	plan = std::move(plan->children[0]);
	PushUnorderedLimitsThroughSingleJoins(*target_outer);
}

}  // namespace yaap
