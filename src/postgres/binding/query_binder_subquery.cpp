#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

std::vector<yaap::ColumnBinding> CollectColumnBindings(yaap::Expression *expression,
													   const std::set<size_t> &allowed_tables);
void CollectColumnBindingsInternal(yaap::Expression *expression,
								   const std::set<size_t> &allowed_tables,
								   std::vector<yaap::ColumnBinding> &bindings,
								   std::set<std::pair<size_t, size_t>> &seen);

std::string
DerivedTableName(yaap::Expression *expression, const std::string &fallback)
{
	if (expression != nullptr && expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		return static_cast<yaap::BoundColumnRefExpression *>(expression)->table_name;
	return fallback;
}

ProducedOutput
MakeProducedOutput(yaap::ColumnBinding binding,
				   std::string table_name,
				   std::string name,
				   LogicalType lt = LogicalType::Invalid(),
				   yaap::Expression *source_expression = nullptr)
{
	ProducedOutput output;
	output.binding = binding;
	output.name = std::move(name);
	output.semantic_key = source_expression != nullptr ? ExpressionSemanticKey(source_expression) : std::string();
	output.table_name = std::move(table_name);
	output.logical_type = lt;
	if (source_expression != nullptr)
	{
		if (!output.logical_type.IsValid())
			output.logical_type = source_expression->return_type;
		if (source_expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(source_expression);
			output.has_source_binding = true;
			output.source_binding = column->binding;
			output.not_null = column->not_null;
		}
	}
	return output;
}

void
CollectColumnBindingsInternal(yaap::Expression *expression,
							  const std::set<size_t> &allowed_tables,
							  std::vector<yaap::ColumnBinding> &bindings,
							  std::set<std::pair<size_t, size_t>> &seen)
{
	if (!expression)
		return;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
			if (allowed_tables.empty() ||
				allowed_tables.find(column->binding.table_index.index) != allowed_tables.end())
			{
				auto key = std::make_pair(column->binding.table_index.index,
										  column->binding.column_index.index);
				if (seen.insert(key).second)
					bindings.push_back(column->binding);
			}
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression);
			for (auto &ch : fn->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			if (fn->filter_expr)
				CollectColumnBindingsInternal(fn->filter_expr.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression);
			for (auto &ch : agg->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			if (agg->filter_expr)
				CollectColumnBindingsInternal(agg->filter_expr.get(), allowed_tables, bindings, seen);
			for (auto &ok : agg->order_by)
				CollectColumnBindingsInternal(ok.expr.get(), allowed_tables, bindings, seen);
			for (auto &da : agg->direct_args)
				CollectColumnBindingsInternal(da.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression)->children)
				CollectColumnBindingsInternal(ch.get(), allowed_tables, bindings, seen);
			break;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression);
			for (auto &chk : c->case_checks)
			{
				CollectColumnBindingsInternal(chk.when_expr.get(), allowed_tables, bindings, seen);
				CollectColumnBindingsInternal(chk.then_expr.get(), allowed_tables, bindings, seen);
			}
			CollectColumnBindingsInternal(c->else_expr.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
			CollectColumnBindingsInternal(
				static_cast<yaap::BoundCastExpression *>(expression)->child.get(),
				allowed_tables, bindings, seen);
			break;
		default:
			break;
	}
}

std::vector<yaap::ColumnBinding>
CollectColumnBindings(yaap::Expression *expression, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> bindings;
	std::set<std::pair<size_t, size_t>> seen;
	CollectColumnBindingsInternal(expression, allowed_tables, bindings, seen);
	return bindings;
}

void
CollectCorrelatedColumnsFromPlanImpl(yaap::LogicalOperator *op,
								 const std::set<size_t> &allowed_tables,
								 std::vector<yaap::ColumnBinding> &bindings,
								 std::set<std::pair<size_t, size_t>> &seen)
{
	if (!op)
		return;
	auto collect_list = [&](std::vector<std::unique_ptr<yaap::Expression>> &exprs) {
		for (auto &e : exprs)
		{
			for (const auto &b : CollectColumnBindings(e.get(), allowed_tables))
			{
				if (seen.insert({b.table_index.index, b.column_index.index}).second)
					bindings.push_back(b);
			}
		}
	};
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
			collect_list(static_cast<yaap::LogicalGet *>(op)->filters);
			break;
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
			collect_list(static_cast<yaap::LogicalFilter *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			collect_list(static_cast<yaap::LogicalProjection *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(op);
			collect_list(agg->groups);
			collect_list(agg->expressions);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DISTINCT:
			collect_list(static_cast<yaap::LogicalDistinct *>(op)->expressions);
			break;
		case yaap::LogicalOperatorType::LOGICAL_ORDER:
			for (auto &o : static_cast<yaap::LogicalOrder *>(op)->orders)
				CollectColumnBindingsInternal(o.expression.get(), allowed_tables, bindings, seen);
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			auto *w = static_cast<yaap::LogicalWindow *>(op);
			collect_list(w->partitions);
			for (auto &o : w->orders)
				CollectColumnBindingsInternal(o.expression.get(), allowed_tables, bindings, seen);
			for (auto &we : w->window_exprs)
			{
				collect_list(we.args);
				if (we.filter_expr)
				{
					for (const auto &b : CollectColumnBindings(we.filter_expr.get(), allowed_tables))
					{
						if (seen.insert({b.table_index.index, b.column_index.index}).second)
							bindings.push_back(b);
					}
				}
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_LIMIT:
		{
			auto *lim = static_cast<yaap::LogicalLimit *>(op);
			CollectColumnBindingsInternal(lim->limit_count.get(), allowed_tables, bindings, seen);
			CollectColumnBindingsInternal(lim->limit_offset.get(), allowed_tables, bindings, seen);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			CollectColumnBindingsInternal(
				static_cast<yaap::LogicalExpandRows *>(op)->repeat_count.get(),
				allowed_tables, bindings, seen);
			break;
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
			for (auto &row : static_cast<yaap::LogicalValues *>(op)->rows)
				collect_list(row);
			break;
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
			collect_list(static_cast<yaap::LogicalComparisonJoin *>(op)->conditions);
			break;
		default:
			break;
	}
	for (auto &ch : op->children)
		CollectCorrelatedColumnsFromPlanImpl(ch.get(), allowed_tables, bindings, seen);
}

bool
IsNotConjunction(yaap::Expression *expression)
{
	if (!expression || expression->type != yaap::ExpressionType::BOUND_CONJUNCTION)
		return false;
	auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
	return conj->conjunction_kind == yaap::ConjunctionKind::NOT && conj->children.size() == 1;
}

yaap::BoundSubqueryExpression *
ExtractTopLevelSubquery(yaap::Expression *expression)
{
	if (!expression)
		return nullptr;
	auto is_quantified_or_exists = [](const yaap::BoundSubqueryExpression *sq) noexcept {
		return sq != nullptr &&
			   (sq->sublink_type == static_cast<int>(EXISTS_SUBLINK) ||
				sq->sublink_type == static_cast<int>(ALL_SUBLINK) ||
				sq->sublink_type == static_cast<int>(ANY_SUBLINK));
	};
	if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
	{
		auto *sq = static_cast<yaap::BoundSubqueryExpression *>(expression);
		return is_quantified_or_exists(sq) ? sq : nullptr;
	}
	if (IsNotConjunction(expression))
	{
		auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
		if (conj->children[0] &&
			conj->children[0]->type == yaap::ExpressionType::BOUND_SUBQUERY)
		{
			auto *sq = static_cast<yaap::BoundSubqueryExpression *>(conj->children[0].get());
			return is_quantified_or_exists(sq) ? sq : nullptr;
		}
	}
	return nullptr;
}

std::unique_ptr<yaap::Expression>
RewriteSubqueryParams(std::unique_ptr<yaap::Expression> expression,
					  const std::vector<ProducedOutput> &outputs,
					  std::set<size_t> &matched_outputs,
					  bool &had_invalid_param)
{
	if (!expression)
		return nullptr;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			for (auto &ch : fn->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param);
			if (fn->filter_expr)
				fn->filter_expr = RewriteSubqueryParams(
					std::move(fn->filter_expr), outputs, matched_outputs, had_invalid_param);
			return expression;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
			for (auto &ch : agg->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param);
			if (agg->filter_expr)
				agg->filter_expr = RewriteSubqueryParams(
					std::move(agg->filter_expr), outputs, matched_outputs, had_invalid_param);
			for (auto &ok : agg->order_by)
				ok.expr = RewriteSubqueryParams(std::move(ok.expr), outputs, matched_outputs, had_invalid_param);
			for (auto &da : agg->direct_args)
				da = RewriteSubqueryParams(std::move(da), outputs, matched_outputs, had_invalid_param);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param);
			return expression;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, matched_outputs, had_invalid_param);
			return expression;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				chk.when_expr = RewriteSubqueryParams(
					std::move(chk.when_expr), outputs, matched_outputs, had_invalid_param);
				chk.then_expr = RewriteSubqueryParams(
					std::move(chk.then_expr), outputs, matched_outputs, had_invalid_param);
			}
			if (c->else_expr)
				c->else_expr = RewriteSubqueryParams(
					std::move(c->else_expr), outputs, matched_outputs, had_invalid_param);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
			cast->child = RewriteSubqueryParams(std::move(cast->child), outputs, matched_outputs, had_invalid_param);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			auto *c = static_cast<yaap::BoundConstantExpression *>(expression.get());
			if (!c->IsNull() && c->Text().rfind("param$", 0) == 0)
			{
				const char *num_str = c->Text().c_str() + 6;
				char *end = nullptr;
				const unsigned long long col_num = std::strtoull(num_str, &end, 10);
				if (end == num_str || (end != nullptr && *end != '\0') ||
					col_num < 1 || col_num > outputs.size())
				{
					had_invalid_param = true;
					return expression;
				}
				const size_t out_idx = static_cast<size_t>(col_num - 1);
				matched_outputs.insert(out_idx);
				const auto &output = outputs[out_idx];
				const LogicalType rt = output.logical_type.IsValid()
					? output.logical_type
					: c->return_type;
				return std::make_unique<yaap::BoundColumnRefExpression>(
					output.binding, "subquery", output.name, rt);
			}
			return expression;
		}
		default:
			return expression;
	}
}

std::unique_ptr<yaap::LogicalOperator>
BuildDependentJoin(QueryBinder &binder,
				   std::unique_ptr<yaap::LogicalOperator> left,
				   yaap::BoundSubqueryExpression *subquery,
				   bool negated,
				   bool top_level_where = false)
{
	if (!subquery || !subquery->subquery_plan)
		throw yaap::UnsupportedQueryException("Unsupported subquery predicate");

	if (subquery->sublink_name == "ALL" && !top_level_where)
		throw yaap::UnsupportedQueryException("Unsupported ALL subquery outside top-level WHERE");

	auto make_bool_test_case = [](int booltesttype, std::unique_ptr<yaap::Expression> cond)
		-> std::unique_ptr<yaap::Expression> {
		if (!cond)
			return nullptr;
		if (booltesttype == IS_NOT_TRUE)
		{
			auto c = std::make_unique<yaap::BoundCaseExpression>(yaap::core::LogicalType::Boolean());
			c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(false)});
			c->else_expr = MakeTypedBoolConst(true);
			return c;
		}
		return MakeBoolIsFalseExpr(booltesttype == IS_NOT_FALSE, std::move(cond));
	};

	std::unique_ptr<yaap::LogicalOperator> right = std::move(subquery->subquery_plan);
	int join_type = yaap::JOIN_SEMI;
	if (subquery->sublink_name == "EXISTS")
	{
		if (top_level_where)
			join_type = negated ? yaap::JOIN_ANTI : yaap::JOIN_SEMI;
		else
			join_type = yaap::JOIN_MARK;
	}
	else if (subquery->sublink_name == "ANY")
	{
		if (top_level_where && !negated)
			join_type = yaap::JOIN_SEMI;
		else
			join_type = yaap::JOIN_MARK;
	}
	else if (subquery->sublink_name == "ALL")
	{
		join_type = negated ? yaap::JOIN_SEMI : yaap::JOIN_ANTI;
	}
	else if (subquery->sublink_name == "ROWCOMPARE" ||
			 subquery->sublink_name == "EXPR" ||
			 subquery->sublink_name == "MULTIEXPR" ||
			 subquery->sublink_name == "ARRAY")
	{
		join_type = yaap::JOIN_SINGLE;
	}

	auto join = std::make_unique<yaap::LogicalDependentJoin>(join_type);
	join->dependent = true;
	join->invert_result = (join_type == yaap::JOIN_MARK) ? negated : false;
	join->null_aware_mark = false;
	join->children.push_back(std::move(left));
	join->children.push_back(std::move(right));

	if (!subquery->children.empty())
	{
		auto outputs = CollectProducedOutputs(join->children[1].get());
		if (!outputs.empty())
		{
			std::set<size_t> matched_outputs;
			bool had_invalid_param = false;
			auto condition = RewriteSubqueryParams(
				std::move(subquery->children[0]), outputs, matched_outputs, had_invalid_param);
			if (had_invalid_param)
				throw yaap::UnsupportedQueryException("Invalid SubLink PARAM_SUBLINK column reference");
			if (condition)
			{
				if (subquery->sublink_name == "ALL")
					condition = make_bool_test_case(negated ? IS_FALSE : IS_NOT_TRUE, std::move(condition));
				join->conditions.push_back(std::move(condition));
			}
		}
	}
	if (subquery->sublink_name == "ALL" && join->conditions.empty())
		throw yaap::UnsupportedQueryException("Unsupported ALL subquery without comparison condition");

	if (subquery->sublink_name == "ANY" && (negated || !top_level_where))
	{
		bool has_equality = false;
		bool keys_proven_not_null = true;
		for (const auto &condition : join->conditions)
		{
			if (!condition || condition->type != yaap::ExpressionType::BOUND_FUNCTION)
				continue;
			auto *function = static_cast<yaap::BoundFunctionExpression *>(condition.get());
			if (function->function_name != "=" || function->children.size() != 2 ||
				function->children[0]->type != yaap::ExpressionType::BOUND_COLUMN_REF ||
				function->children[1]->type != yaap::ExpressionType::BOUND_COLUMN_REF)
				continue;
			has_equality = true;
			keys_proven_not_null = keys_proven_not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[0].get())->not_null &&
				static_cast<yaap::BoundColumnRefExpression *>(function->children[1].get())->not_null;
		}
		if (top_level_where && negated && !has_equality)
		{
			/* Non-equality `NOT (x op ANY (subq))` lowers to ANTI join with
			 * `(x op y) IS NOT FALSE` so any NULL comparison rejects the row. */
			join->join_type = yaap::JOIN_ANTI;
			join->invert_result = false;
			join->null_aware_mark = false;
			for (auto &condition : join->conditions)
				condition = make_bool_test_case(IS_NOT_FALSE, std::move(condition));
			if (join->conditions.empty())
				throw yaap::UnsupportedQueryException("Unsupported negated ANY subquery without condition");
		}
		else
		{
			join->null_aware_mark = !has_equality || !keys_proven_not_null;
		}
	}

	if (join->join_type == yaap::JOIN_MARK)
	{
		join->mark_index = binder.GenerateTableIndex();
		join->has_mark_index = true;
	}

	if (!join->children.empty() && join->children[0] != nullptr)
		join->estimated_cardinality = join->children[0]->estimated_cardinality;

	std::set<size_t> left_tables;
	CollectOutputTables(join->children[0].get(), left_tables);
	join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
	if (!join->correlated_columns.empty())
	{
		join->perform_delim = true;
		join->any_join = (join->join_type == yaap::JOIN_MARK);
	}
	else
	{
		join->dependent = false;
		join->perform_delim = false;
		join->any_join = false;
		join->type = yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
	}
	return join;
}

inline LogicalType
MergeRewrittenColumnType(const LogicalType &produced_lt, const LogicalType &expr_lt) noexcept
{
	if (!produced_lt.IsValid())
		return expr_lt;
	if (expr_lt.IsValid() &&
		expr_lt.id == produced_lt.id &&
		expr_lt.physical_type == produced_lt.physical_type &&
		expr_lt.collation_tag != 0 &&
		expr_lt.collation_tag != produced_lt.collation_tag)
	{
		LogicalType out = produced_lt;
		out.collation_tag = expr_lt.collation_tag;
		out.capabilities = expr_lt.capabilities;
		out.flags = expr_lt.flags;
		return out;
	}
	return produced_lt;
}

std::unique_ptr<yaap::Expression>
TryRewriteToProducedOutput(yaap::LogicalOperator *input,
						   yaap::Expression *expression,
						   const std::string &fingerprint)
{
	if (input == nullptr || expression == nullptr)
		return nullptr;

	auto outputs = CollectProducedOutputs(input);
	auto find_unique = [&](auto predicate) -> const ProducedOutput * {
		const ProducedOutput *matched_output = nullptr;
		for (const auto &output : outputs)
		{
			if (!predicate(output))
				continue;
			if (matched_output != nullptr)
				return nullptr;
			matched_output = &output;
		}
		return matched_output;
	};

	const ProducedOutput *matched_output = nullptr;
	if (expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
	{
		auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
		matched_output = find_unique([&](const ProducedOutput &output) {
			return SameBinding(output.binding, column->binding);
		});
		if (matched_output == nullptr)
		{
			matched_output = find_unique([&](const ProducedOutput &output) {
				return output.has_source_binding && SameBinding(output.source_binding, column->binding);
			});
		}
	}
	if (matched_output == nullptr)
	{
		matched_output = find_unique([&](const ProducedOutput &output) {
			return !output.semantic_key.empty() && output.semantic_key == fingerprint;
		});
	}
	if (matched_output == nullptr)
		return nullptr;

	const LogicalType col_lt = MergeRewrittenColumnType(
		matched_output->logical_type, expression->return_type);
	auto result = std::make_unique<yaap::BoundColumnRefExpression>(
		matched_output->binding,
		matched_output->table_name.empty() ? "output" : matched_output->table_name,
		matched_output->name,
		col_lt);
	result->not_null = matched_output->not_null;
	return result;
}

}  // namespace

namespace binder_detail {

yaap::LogicalOperator *
SkipTransparentOperators(yaap::LogicalOperator *input)
{
	while (input && (
			   (input->type == yaap::LogicalOperatorType::LOGICAL_FILTER && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_ORDER && input->children.size() == 1) ||
			   (input->type == yaap::LogicalOperatorType::LOGICAL_LIMIT && input->children.size() == 1)))
	{
		input = input->children[0].get();
	}
	return input;
}

std::vector<ProducedOutput>
CollectProducedOutputs(yaap::LogicalOperator *input)
{
	std::vector<ProducedOutput> outputs;
	input = SkipTransparentOperators(input);
	if (!input)
		return outputs;

	switch (input->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
		{
			auto *projection = static_cast<yaap::LogicalProjection *>(input);
			for (size_t idx = 0; idx < projection->expressions.size(); ++idx)
			{
				auto *source = projection->expressions[idx].get();
				std::string name = idx < projection->output_names.size()
					? projection->output_names[idx]
					: "col" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "proj"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *aggregate = static_cast<yaap::LogicalAggregate *>(input);
			for (size_t idx = 0; idx < aggregate->groups.size(); ++idx)
			{
				auto *source = aggregate->groups[idx].get();
				std::string name = idx < aggregate->group_names.size()
					? aggregate->group_names[idx]
					: "group" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{aggregate->group_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "group"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx)
			{
				auto *source = aggregate->expressions[idx].get();
				std::string name = idx < aggregate->aggregate_names.size()
					? aggregate->aggregate_names[idx]
					: "agg" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{aggregate->aggregate_index, yaap::ProjectionIndex{idx}},
					"agg",
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(input);
			std::vector<ProducedOutput> left_outs;
			std::vector<ProducedOutput> right_outs;
			if (!setop->children.empty() && setop->children[0] != nullptr)
				left_outs = CollectProducedOutputs(setop->children[0].get());
			if (setop->children.size() > 1 && setop->children[1] != nullptr)
				right_outs = CollectProducedOutputs(setop->children[1].get());
			for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
			{
				LogicalType lt = (idx < setop->output_types.size() && setop->output_types[idx].IsValid())
					? setop->output_types[idx]
					: ((idx < left_outs.size()) ? left_outs[idx].logical_type : LogicalType::Invalid());
				if ((idx >= setop->output_types.size() || !setop->output_types[idx].IsValid()) &&
					idx < right_outs.size() &&
					lt.id == yaap::core::LogicalTypeId::DECIMAL &&
					right_outs[idx].logical_type.id == yaap::core::LogicalTypeId::DECIMAL)
				{
					const int8_t ms = std::max(lt.scale, right_outs[idx].logical_type.scale);
					const uint8_t mp = std::max(lt.precision, right_outs[idx].logical_type.precision);
					const uint8_t op = (ms > 6 || mp > 18) ? 38 : 18;
					lt = LogicalType::Decimal(op, ms);
				}
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
					"setop",
					setop->output_names[idx],
					lt);
				if (idx < setop->output_semantic_keys.size() && !setop->output_semantic_keys[idx].empty())
					out.semantic_key = setop->output_semantic_keys[idx];
				outputs.push_back(std::move(out));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			auto *window = static_cast<yaap::LogicalWindow *>(input);
			if (window->children.size() == 1 && window->children[0] != nullptr)
			{
				auto child_outputs = CollectProducedOutputs(window->children[0].get());
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			for (size_t idx = 0; idx < window->function_names.size(); ++idx)
			{
				const LogicalType lt = idx < window->window_exprs.size()
					? window->window_exprs[idx].return_type
					: LogicalType::Invalid();
				std::string name = idx < window->output_names.size()
					? window->output_names[idx]
					: "window" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{window->table_index, yaap::ProjectionIndex{idx}},
					"window",
					std::move(name),
					lt));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
		{
			auto *delim_get = static_cast<yaap::LogicalDelimGet *>(input);
			for (size_t idx = 0; idx < delim_get->correlated_columns.size(); ++idx)
			{
				std::string name = idx < delim_get->output_names.size()
					? delim_get->output_names[idx]
					: "delim" + std::to_string(idx + 1);
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{delim_get->table_index, yaap::ProjectionIndex{idx}},
					"delim",
					std::move(name)));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		{
			if (input->children.size() == 2)
				return CollectProducedOutputs(input->children[1].get());
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
		{
			if (input->children.size() == 3)
				return CollectProducedOutputs(input->children[2].get());
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
		{
			auto *cte_ref = static_cast<yaap::LogicalCTERef *>(input);
			for (size_t idx = 0; idx < cte_ref->output_names.size(); ++idx)
			{
				const LogicalType lt = idx < cte_ref->output_types.size()
					? cte_ref->output_types[idx].logical_type
					: LogicalType::Invalid();
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{cte_ref->table_index, yaap::ProjectionIndex{idx}},
					cte_ref->cte_name.empty() ? "cte" : cte_ref->cte_name,
					cte_ref->output_names[idx],
					lt));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
		{
			auto *join = dynamic_cast<yaap::LogicalComparisonJoin *>(input);
			const bool left_only_output = (join != nullptr) &&
				(join->join_type == yaap::JOIN_MARK ||
				 join->join_type == yaap::JOIN_SEMI ||
				 join->join_type == yaap::JOIN_ANTI);
			for (size_t child_idx = 0; child_idx < input->children.size(); ++child_idx)
			{
				if (left_only_output && child_idx > 0)
					continue;
				auto child_outputs = CollectProducedOutputs(input->children[child_idx].get());
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			if (join != nullptr && join->has_mark_index)
			{
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{join->mark_index, yaap::ProjectionIndex{0}},
					"subquery",
					"mark",
					LogicalType::Boolean()));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_GET:
		{
			auto *get = static_cast<yaap::LogicalGet *>(input);
			for (size_t idx = 0; idx < get->output_names.size(); ++idx)
			{
				const LogicalType lt = idx < get->output_types.size()
					? get->output_types[idx].logical_type
					: LogicalType::Invalid();
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{get->table_index, yaap::ProjectionIndex{idx}},
					get->table_name,
					get->output_names[idx],
					lt));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DUMMY:
		{
			auto *dummy = static_cast<yaap::LogicalDummyScan *>(input);
			outputs.push_back(MakeProducedOutput(
				yaap::ColumnBinding{dummy->table_index, yaap::ProjectionIndex{0}},
				"dummy",
				"__yaap_dummy",
				LogicalType::Boolean()));
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
		{
			auto *values = static_cast<yaap::LogicalValues *>(input);
			if (values->projected_columns.empty())
			{
				for (size_t idx = 0; idx < values->output_types.size(); ++idx)
				{
					const std::string cname = idx < values->output_names.size()
						? values->output_names[idx]
						: ("column" + std::to_string(idx + 1));
					outputs.push_back(MakeProducedOutput(
						yaap::ColumnBinding{values->table_index, yaap::ProjectionIndex{idx}},
						"values",
						cname,
						values->output_types[idx].logical_type));
				}
			}
			else
			{
				for (auto proj_idx : values->projected_columns)
				{
					const std::string cname = proj_idx.index < values->output_names.size()
						? values->output_names[proj_idx.index]
						: ("column" + std::to_string(proj_idx.index + 1));
					const LogicalType lt = proj_idx.index < values->output_types.size()
						? values->output_types[proj_idx.index].logical_type
						: LogicalType::Invalid();
					outputs.push_back(MakeProducedOutput(
						yaap::ColumnBinding{values->table_index, proj_idx},
						"values",
						cname,
						lt));
				}
			}
			break;
		}
		default:
			break;
	}
	return outputs;
}

std::vector<yaap::ColumnBinding>
CollectCorrelatedColumnsFromPlan(yaap::LogicalOperator *op, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> bindings;
	std::set<std::pair<size_t, size_t>> seen;
	CollectCorrelatedColumnsFromPlanImpl(op, allowed_tables, bindings, seen);
	return bindings;
}

void
CollectOutputTables(yaap::LogicalOperator *op, std::set<size_t> &table_indexes)
{
	if (!op)
		return;
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
			table_indexes.insert(static_cast<yaap::LogicalGet *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			table_indexes.insert(static_cast<yaap::LogicalProjection *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(op);
			table_indexes.insert(agg->group_index.index);
			table_indexes.insert(agg->aggregate_index.index);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
			table_indexes.insert(static_cast<yaap::LogicalSetOperation *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
			table_indexes.insert(static_cast<yaap::LogicalWindow *>(op)->table_index.index);
			break;
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
			table_indexes.insert(static_cast<yaap::LogicalDelimGet *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
				CollectOutputTables(op->children[1].get(), table_indexes);
			return;
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3)
				CollectOutputTables(op->children[2].get(), table_indexes);
			return;
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
			table_indexes.insert(static_cast<yaap::LogicalCTERef *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_DUMMY:
			table_indexes.insert(static_cast<yaap::LogicalDummyScan *>(op)->table_index.index);
			return;
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
			table_indexes.insert(static_cast<yaap::LogicalValues *>(op)->table_index.index);
			return;
		default:
			break;
	}
	for (auto &ch : op->children)
		CollectOutputTables(ch.get(), table_indexes);
}

std::string
ExpressionSemanticKey(yaap::Expression *expression)
{
	if (!expression)
		return "<null>";

	std::stringstream ss;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		{
			auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression);
			ss << "col:" << column->binding.table_index.index << "."
			   << column->binding.column_index.index << ":"
			   << column->table_name << "." << column->column_name;
			break;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			auto *constant = static_cast<yaap::BoundConstantExpression *>(expression);
			ss << "const:" << (constant->IsNull() ? "NULL" : constant->Text());
			break;
		}
		case yaap::ExpressionType::BOUND_SQL_VALUE:
		{
			auto *sv = static_cast<yaap::BoundSqlValueExpression *>(expression);
			ss << "sqlval:" << sv->name;
			break;
		}
		case yaap::ExpressionType::BOUND_PARAM:
		{
			auto *p = static_cast<yaap::BoundParamExpression *>(expression);
			ss << "param:" << p->param_id;
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *function = static_cast<yaap::BoundFunctionExpression *>(expression);
			ss << "fn:" << function->function_name << "(";
			for (size_t i = 0; i < function->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(function->children[i].get());
			}
			ss << ")";
			if (function->filter_expr)
				ss << " filter(" << ExpressionSemanticKey(function->filter_expr.get()) << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *aggregate = static_cast<yaap::BoundAggregateExpression *>(expression);
			ss << "agg:" << aggregate->function_name
			   << (aggregate->is_distinct ? ":distinct" : ":all")
			   << (aggregate->is_ordered_set ? ":ordset" : "")
			   << (aggregate->distinct_keep_nulls ? ":keepnull" : "")
			   << "(";
			for (size_t i = 0; i < aggregate->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(aggregate->children[i].get());
			}
			ss << ")";
			if (aggregate->filter_expr)
				ss << " filter(" << ExpressionSemanticKey(aggregate->filter_expr.get()) << ")";
			if (!aggregate->order_by.empty())
			{
				ss << " order(";
				for (size_t i = 0; i < aggregate->order_by.size(); ++i)
				{
					if (i > 0) ss << ",";
					ss << ExpressionSemanticKey(aggregate->order_by[i].expr.get())
					   << ":" << (aggregate->order_by[i].ascending ? "asc" : "desc")
					   << ":" << (aggregate->order_by[i].nulls_first ? "nf" : "nl")
					   << ":" << aggregate->order_by[i].collation_tag;
				}
				ss << ")";
			}
			if (!aggregate->direct_args.empty())
			{
				ss << " direct(";
				for (size_t i = 0; i < aggregate->direct_args.size(); ++i)
				{
					if (i > 0) ss << ",";
					ss << ExpressionSemanticKey(aggregate->direct_args[i].get());
				}
				ss << ")";
			}
			break;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			auto *conjunction = static_cast<yaap::BoundConjunctionExpression *>(expression);
			ss << "conj:" << static_cast<int>(conjunction->conjunction_kind) << "(";
			for (size_t i = 0; i < conjunction->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(conjunction->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression);
			ss << "subquery:" << subquery->sublink_name
			   << "[" << subquery->subplan_semantic_key << "](";
			for (size_t i = 0; i < subquery->children.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << ExpressionSemanticKey(subquery->children[i].get());
			}
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression);
			ss << "case(";
			for (size_t i = 0; i < c->case_checks.size(); ++i)
			{
				if (i > 0) ss << ",";
				ss << "when(" << ExpressionSemanticKey(c->case_checks[i].when_expr.get())
				   << "," << ExpressionSemanticKey(c->case_checks[i].then_expr.get()) << ")";
			}
			if (c->else_expr)
				ss << ",else(" << ExpressionSemanticKey(c->else_expr.get()) << ")";
			ss << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression);
			ss << "cast:" << cast->return_type.ToString() << "("
			   << ExpressionSemanticKey(cast->child.get()) << ")";
			break;
		}
		default:
			ss << "opaque";
			break;
	}
	return ss.str();
}

std::string
DerivedColumnName(yaap::Expression *expression, size_t index)
{
	if (!expression)
		return "col" + std::to_string(index + 1);
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
			return static_cast<yaap::BoundColumnRefExpression *>(expression)->column_name;
		case yaap::ExpressionType::BOUND_AGGREGATE:
			return static_cast<yaap::BoundAggregateExpression *>(expression)->function_name;
		case yaap::ExpressionType::BOUND_CONSTANT:
			return "const";
		default:
			return "col" + std::to_string(index + 1);
	}
}

static std::unique_ptr<yaap::Expression>
MakeIsTrueGuardExpr(std::unique_ptr<yaap::Expression> cond)
{
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(true)});
	c->else_expr = MakeTypedBoolConst(false);
	return c;
}

static std::unique_ptr<yaap::Expression>
MakeIsNotTrueGuardExpr(std::unique_ptr<yaap::Expression> cond)
{
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{std::move(cond), MakeTypedBoolConst(false)});
	c->else_expr = MakeTypedBoolConst(true);
	return c;
}

static std::unique_ptr<yaap::Expression>
ConjoinGuardExprs(const yaap::Expression *lhs, std::unique_ptr<yaap::Expression> rhs)
{
	if (!rhs)
		return lhs ? lhs->Copy() : nullptr;
	if (!lhs)
		return rhs;
	auto conj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::AND);
	conj->return_type = LogicalType::Boolean();
	conj->children.push_back(lhs->Copy());
	conj->children.push_back(std::move(rhs));
	return conj;
}

static bool
IsSubqueryProvablyAtMostOneRow(const yaap::LogicalOperator *op)
{
	while (op != nullptr)
	{
		switch (op->type)
		{
			case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			case yaap::LogicalOperatorType::LOGICAL_FILTER:
			case yaap::LogicalOperatorType::LOGICAL_ORDER:
				if (op->children.size() != 1 || op->children[0] == nullptr)
					return false;
				op = op->children[0].get();
				continue;
			case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				if (op->children.size() != 2 || op->children[1] == nullptr)
					return false;
				op = op->children[1].get();
				continue;
			case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
			{
				const auto *agg = static_cast<const yaap::LogicalAggregate *>(op);
				return agg->groups.empty();
			}
			case yaap::LogicalOperatorType::LOGICAL_DUMMY:
				return true;
			case yaap::LogicalOperatorType::LOGICAL_VALUES:
				return static_cast<const yaap::LogicalValues *>(op)->rows.size() <= 1;
			case yaap::LogicalOperatorType::LOGICAL_LIMIT:
			{
				const auto *lim = static_cast<const yaap::LogicalLimit *>(op);
				if (lim->limit_with_ties || !lim->limit_count ||
					lim->limit_count->type != yaap::ExpressionType::BOUND_CONSTANT)
					return false;
				const auto *c = static_cast<const yaap::BoundConstantExpression *>(lim->limit_count.get());
				return !c->IsNull() && c->val.HasInt64() &&
					c->val.GetInt64() >= 0 && c->val.GetInt64() <= 1;
			}
			default:
				return false;
		}
	}
	return false;
}

static bool
IsGuaranteedNonThrowingExpr(const yaap::Expression *expr) noexcept
{
	if (!expr)
		return true;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_CONSTANT:
		case yaap::ExpressionType::BOUND_PARAM:
		case yaap::ExpressionType::BOUND_SQL_VALUE:
			return true;
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get()))
					return false;
			return true;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (!IsGuaranteedNonThrowingExpr(chk.when_expr.get()) ||
					!IsGuaranteedNonThrowingExpr(chk.then_expr.get()))
					return false;
			}
			return IsGuaranteedNonThrowingExpr(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (fn->bound_fn.provider != yaap::core::FunctionProviderKind::NATIVE)
				return false;
			switch (fn->bound_fn.native_kernel_id)
			{
				case yaap::core::NativeKernelId::kCmpU8:
				case yaap::core::NativeKernelId::kCmpI16:
				case yaap::core::NativeKernelId::kCmpI32:
				case yaap::core::NativeKernelId::kCmpI64:
				case yaap::core::NativeKernelId::kCmpU32:
				case yaap::core::NativeKernelId::kCmpDec:
				case yaap::core::NativeKernelId::kCmpF32:
				case yaap::core::NativeKernelId::kCmpF64:
				case yaap::core::NativeKernelId::kCmpStrEqNe:
				case yaap::core::NativeKernelId::kCmpBytesEqNe:
				case yaap::core::NativeKernelId::kCmpInterval:
				case yaap::core::NativeKernelId::kCmpTimetz:
				case yaap::core::NativeKernelId::kIsNull:
				case yaap::core::NativeKernelId::kIsNotNull:
				case yaap::core::NativeKernelId::kCoalesce:
				case yaap::core::NativeKernelId::kCopySlot:
					break;
				default:
					return false;
			}
			for (const auto &ch : fn->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get()))
					return false;
			return IsGuaranteedNonThrowingExpr(fn->filter_expr.get());
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(expr);
			if (!agg->bound_agg.IsCountStar() &&
				!agg->bound_agg.IsCount() &&
				!agg->bound_agg.IsMin() &&
				!agg->bound_agg.IsMax())
				return false;
			for (const auto &ch : agg->children)
				if (!IsGuaranteedNonThrowingExpr(ch.get()))
					return false;
			if (!IsGuaranteedNonThrowingExpr(agg->filter_expr.get()))
				return false;
			for (const auto &ok : agg->order_by)
				if (!IsGuaranteedNonThrowingExpr(ok.expr.get()))
					return false;
			for (const auto &da : agg->direct_args)
				if (!IsGuaranteedNonThrowingExpr(da.get()))
					return false;
			return true;
		}
		default:
			return false;
	}
}

static bool
IsGuaranteedNonThrowingSubplan(const yaap::LogicalOperator *op) noexcept
{
	if (!op)
		return true;
	auto all_safe = [](const std::vector<std::unique_ptr<yaap::Expression>> &exprs) noexcept {
		for (const auto &e : exprs)
			if (!IsGuaranteedNonThrowingExpr(e.get()))
				return false;
		return true;
	};
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
			if (!all_safe(static_cast<const yaap::LogicalGet *>(op)->filters))
				return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
			if (!all_safe(static_cast<const yaap::LogicalFilter *>(op)->expressions))
				return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
			if (!all_safe(static_cast<const yaap::LogicalProjection *>(op)->expressions))
				return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			const auto *agg = static_cast<const yaap::LogicalAggregate *>(op);
			if (!all_safe(agg->groups) || !all_safe(agg->expressions))
				return false;
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DISTINCT:
			if (!all_safe(static_cast<const yaap::LogicalDistinct *>(op)->expressions))
				return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const yaap::LogicalOrder *>(op)->orders)
				if (!IsGuaranteedNonThrowingExpr(o.expression.get()))
					return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			const auto *w = static_cast<const yaap::LogicalWindow *>(op);
			if (!all_safe(w->partitions))
				return false;
			for (const auto &o : w->orders)
				if (!IsGuaranteedNonThrowingExpr(o.expression.get()))
					return false;
			for (const auto &we : w->window_exprs)
			{
				if (!all_safe(we.args) || !IsGuaranteedNonThrowingExpr(we.filter_expr.get()))
					return false;
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_LIMIT:
		{
			const auto *lim = static_cast<const yaap::LogicalLimit *>(op);
			if (!IsGuaranteedNonThrowingExpr(lim->limit_count.get()) ||
				!IsGuaranteedNonThrowingExpr(lim->limit_offset.get()))
				return false;
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const yaap::LogicalValues *>(op)->rows)
				if (!all_safe(row))
					return false;
			break;
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
		{
			const auto *j = static_cast<const yaap::LogicalComparisonJoin *>(op);
			if (j->join_type == yaap::JOIN_SINGLE || !all_safe(j->conditions))
				return false;
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_DUMMY:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
		case yaap::LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			break;
		default:
			return false;
	}
	for (const auto &ch : op->children)
		if (!IsGuaranteedNonThrowingSubplan(ch.get()))
			return false;
	return true;
}

static bool
IsNonThrowingEqualityFilter(const yaap::Expression *expr) noexcept
{
	if (!expr || expr->type != yaap::ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
	if (fn->function_name != "=" || fn->children.size() != 2)
		return false;
	return IsGuaranteedNonThrowingExpr(fn);
}

static std::unique_ptr<yaap::Expression>
WrapFilterWithGuardCase(const yaap::Expression &guard_expr,
						std::unique_ptr<yaap::Expression> pred)
{
	if (!pred || IsNonThrowingEqualityFilter(pred.get()) || IsGuaranteedNonThrowingExpr(pred.get()))
		return pred;
	auto c = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
	c->case_checks.push_back(yaap::CaseCheck{guard_expr.Copy(), std::move(pred)});
	c->else_expr = MakeTypedBoolConst(false);
	return c;
}

static void
InjectSubqueryBranchGuard(std::unique_ptr<yaap::LogicalOperator> &op,
						  const yaap::Expression &guard_expr)
{
	if (!op)
		return;
	switch (op->type)
	{
		case yaap::LogicalOperatorType::LOGICAL_GET:
		{
			auto *get = static_cast<yaap::LogicalGet *>(op.get());
			for (auto &f : get->filters)
				f = WrapFilterWithGuardCase(guard_expr, std::move(f));
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->estimated_cardinality = op->estimated_cardinality;
			flt->expressions.push_back(guard_expr.Copy());
			flt->children.push_back(std::move(op));
			op = std::move(flt);
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_DUMMY:
		case yaap::LogicalOperatorType::LOGICAL_VALUES:
		case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
		{
			auto flt = std::make_unique<yaap::LogicalFilter>();
			flt->estimated_cardinality = op->estimated_cardinality;
			flt->expressions.push_back(guard_expr.Copy());
			flt->children.push_back(std::move(op));
			op = std::move(flt);
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_FILTER:
		{
			auto *flt = static_cast<yaap::LogicalFilter *>(op.get());
			for (auto &e : flt->expressions)
				e = WrapFilterWithGuardCase(guard_expr, std::move(e));
			if (!flt->children.empty())
				InjectSubqueryBranchGuard(flt->children[0], guard_expr);
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
		{
			auto *j = static_cast<yaap::LogicalComparisonJoin *>(op.get());
			for (auto &c : j->conditions)
				c = WrapFilterWithGuardCase(guard_expr, std::move(c));
			if (j->join_type == yaap::JOIN_INNER || j->join_type == yaap::JOIN_FULL)
			{
				for (auto &ch : j->children)
					InjectSubqueryBranchGuard(ch, guard_expr);
			}
			else if (j->join_type == yaap::JOIN_RIGHT)
			{
				if (!j->children.empty() && !IsGuaranteedNonThrowingSubplan(j->children[0].get()))
					InjectSubqueryBranchGuard(j->children[0], guard_expr);
				if (j->children.size() > 1)
					InjectSubqueryBranchGuard(j->children[1], guard_expr);
			}
			else if (!j->children.empty())
			{
				InjectSubqueryBranchGuard(j->children[0], guard_expr);
				if (j->children.size() > 1 && !IsGuaranteedNonThrowingSubplan(j->children[1].get()))
					InjectSubqueryBranchGuard(j->children[1], guard_expr);
			}
			return;
		}
		case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			if (op->children.size() == 2)
			{
				InjectSubqueryBranchGuard(op->children[0], guard_expr);
				InjectSubqueryBranchGuard(op->children[1], guard_expr);
			}
			return;
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
			if (op->children.size() == 3)
			{
				InjectSubqueryBranchGuard(op->children[0], guard_expr);
				InjectSubqueryBranchGuard(op->children[2], guard_expr);
			}
			return;
		default:
			for (auto &ch : op->children)
				InjectSubqueryBranchGuard(ch, guard_expr);
			return;
	}
}

static bool
ContainsUnmaterializedAggOrWindow(const yaap::Expression *expr)
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_AGGREGATE:
		case yaap::ExpressionType::BOUND_SUBQUERY:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (fn->winref != 0)
				return true;
			for (const auto &ch : fn->children)
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			return ContainsUnmaterializedAggOrWindow(fn->filter_expr.get());
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
				if (ContainsUnmaterializedAggOrWindow(ch.get()))
					return true;
			return false;
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *c = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : c->case_checks)
			{
				if (ContainsUnmaterializedAggOrWindow(chk.when_expr.get()) ||
					ContainsUnmaterializedAggOrWindow(chk.then_expr.get()))
					return true;
			}
			return ContainsUnmaterializedAggOrWindow(c->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ContainsUnmaterializedAggOrWindow(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get());
		default:
			return false;
	}
}

static bool
PromoteScalarSubqueryExpressionImpl(std::unique_ptr<yaap::Expression> &expression,
									std::unique_ptr<yaap::LogicalOperator> &plan,
									QueryBinder &binder,
									const yaap::Expression *active_guard)
{
	if (!expression)
		return false;

	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			bool promoted = false;
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			if (fn->function_name == "coalesce" ||
				fn->bound_fn.native_kernel_id == yaap::core::NativeKernelId::kCoalesce)
			{
				std::unique_ptr<yaap::Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (auto &c : fn->children)
				{
					promoted = PromoteScalarSubqueryExpressionImpl(
						c, plan, binder, running_guard.get()) || promoted;
					if (c)
					{
						running_guard = ConjoinGuardExprs(
							running_guard.get(),
							MakeNullCheckExpr(/*invert=*/false, c->Copy()));
					}
				}
				return promoted;
			}
			if (fn->winref != 0 && fn->filter_expr != nullptr)
			{
				std::unique_ptr<yaap::Expression> elem_guard =
					active_guard ? active_guard->Copy() : nullptr;
				promoted = PromoteScalarSubqueryExpressionImpl(
					fn->filter_expr, plan, binder, elem_guard.get()) || promoted;
				if (fn->filter_expr)
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(fn->filter_expr->Copy()));
				for (auto &c : fn->children)
					promoted = PromoteScalarSubqueryExpressionImpl(
						c, plan, binder, elem_guard.get()) || promoted;
				return promoted;
			}
			for (auto &c : fn->children)
				promoted = PromoteScalarSubqueryExpressionImpl(c, plan, binder, active_guard) || promoted;
			if (fn->filter_expr)
				promoted = PromoteScalarSubqueryExpressionImpl(fn->filter_expr, plan, binder, active_guard) || promoted;

			if (fn->function_name == "__deferred_distinct_from" && fn->children.size() == 1)
			{
				expression = ExpandDistinctExprCase(std::move(fn->children[0]));
				return true;
			}
			if (fn->function_name == "__deferred_nullif" && fn->children.size() == 2)
			{
				const uint32_t opfuncid = static_cast<uint32_t>(fn->bound_fn.bind_data.i32);
				const uint32_t inputcollid = static_cast<uint32_t>(fn->bound_fn.bind_data.i64);
				const bool reconcile_untyped = (fn->bound_fn.bind_data.flags != 0);
				expression = ExpandNullIfCase(
					std::move(fn->children[0]),
					std::move(fn->children[1]),
					opfuncid,
					inputcollid,
					reconcile_untyped,
					fn->return_type,
					binder.GetTypeRegistry());
				return true;
			}
			static constexpr const char kDeferredSaopPrefix[] = "__deferred_saop:";
			static constexpr size_t kDeferredSaopPrefixLen = sizeof(kDeferredSaopPrefix) - 1;
			if (fn->function_name.rfind(kDeferredSaopPrefix, 0) == 0 && !fn->children.empty())
			{
				const std::string opname = fn->function_name.substr(kDeferredSaopPrefixLen);
				const bool use_or = (fn->bound_fn.bind_data.flags != 0);
				const uint32_t opfuncid = static_cast<uint32_t>(fn->bound_fn.bind_data.i32);
				const uint32_t inputcollid = static_cast<uint32_t>(fn->bound_fn.bind_data.i64);
				auto lhs = std::move(fn->children[0]);
				std::vector<std::unique_ptr<yaap::Expression>> elems;
				elems.reserve(fn->children.size() - 1);
				for (size_t i = 1; i < fn->children.size(); ++i)
					elems.push_back(std::move(fn->children[i]));
				expression = ExpandScalarArrayOp(
					std::move(lhs),
					std::move(elems),
					use_or,
					opname,
					opfuncid,
					inputcollid,
					binder.GetTypeRegistry());
				return true;
			}
			if (fn->function_name == "__deferred_row_compare")
			{
				if (fn->bound_fn.host_payload.size() < sizeof(int32_t) + sizeof(uint32_t) ||
					(fn->children.size() % 2) != 0)
					return false;
				int32_t cmptype = 0;
				uint32_t n_pairs = 0;
				std::memcpy(&cmptype, fn->bound_fn.host_payload.data(), sizeof(cmptype));
				std::memcpy(&n_pairs, fn->bound_fn.host_payload.data() + sizeof(cmptype), sizeof(n_pairs));
				const size_t expected_bytes = sizeof(cmptype) + sizeof(n_pairs) +
					static_cast<size_t>(n_pairs) * sizeof(RowComparePairMeta);
				if (n_pairs == 0 || fn->children.size() != static_cast<size_t>(n_pairs) * 2 ||
					fn->bound_fn.host_payload.size() != expected_bytes)
					return false;
				std::vector<RowComparePairMeta> pairs(n_pairs);
				std::memcpy(pairs.data(),
							fn->bound_fn.host_payload.data() + sizeof(cmptype) + sizeof(n_pairs),
							static_cast<size_t>(n_pairs) * sizeof(RowComparePairMeta));
				std::vector<std::unique_ptr<yaap::Expression>> largs;
				std::vector<std::unique_ptr<yaap::Expression>> rargs;
				largs.reserve(n_pairs);
				rargs.reserve(n_pairs);
				for (uint32_t i = 0; i < n_pairs; ++i)
				{
					largs.push_back(std::move(fn->children[i * 2]));
					rargs.push_back(std::move(fn->children[i * 2 + 1]));
				}
				expression = ExpandRowCompareExpr(
					cmptype, pairs, largs, rargs, binder.GetTypeRegistry());
				return true;
			}
			return promoted;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			bool promoted = false;
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
			std::unique_ptr<yaap::Expression> elem_guard =
				active_guard ? active_guard->Copy() : nullptr;
			if (agg->filter_expr)
			{
				promoted = PromoteScalarSubqueryExpressionImpl(
					agg->filter_expr, plan, binder, elem_guard.get()) || promoted;
				if (agg->filter_expr)
					elem_guard = ConjoinGuardExprs(
						elem_guard.get(), MakeIsTrueGuardExpr(agg->filter_expr->Copy()));
			}
			for (auto &c : agg->children)
				promoted = PromoteScalarSubqueryExpressionImpl(c, plan, binder, elem_guard.get()) || promoted;
			for (auto &ok : agg->order_by)
				promoted = PromoteScalarSubqueryExpressionImpl(ok.expr, plan, binder, elem_guard.get()) || promoted;
			for (auto &da : agg->direct_args)
				promoted = PromoteScalarSubqueryExpressionImpl(da, plan, binder, active_guard) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			bool promoted = false;
			auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression.get());
			if (conj->conjunction_kind == yaap::ConjunctionKind::AND ||
				conj->conjunction_kind == yaap::ConjunctionKind::OR)
			{
				const bool is_and = (conj->conjunction_kind == yaap::ConjunctionKind::AND);
				std::unique_ptr<yaap::Expression> running_guard =
					active_guard ? active_guard->Copy() : nullptr;
				for (auto &c : conj->children)
				{
					promoted = PromoteScalarSubqueryExpressionImpl(
						c, plan, binder, running_guard.get()) || promoted;
					if (c)
					{
						auto step_guard = is_and
							? std::unique_ptr<yaap::Expression>(
								  MakeBoolIsFalseExpr(/*invert=*/true, c->Copy()))
							: MakeIsNotTrueGuardExpr(c->Copy());
						running_guard = ConjoinGuardExprs(running_guard.get(), std::move(step_guard));
					}
				}
				return promoted;
			}
			for (auto &c : conj->children)
				promoted = PromoteScalarSubqueryExpressionImpl(c, plan, binder, active_guard) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			bool promoted = false;
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			std::unique_ptr<yaap::Expression> running_guard =
				active_guard ? active_guard->Copy() : nullptr;
			for (auto &chk : c->case_checks)
			{
				promoted = PromoteScalarSubqueryExpressionImpl(
					chk.when_expr, plan, binder, running_guard.get()) || promoted;
				std::unique_ptr<yaap::Expression> then_guard = chk.when_expr
					? ConjoinGuardExprs(running_guard.get(), MakeIsTrueGuardExpr(chk.when_expr->Copy()))
					: (running_guard ? running_guard->Copy() : nullptr);
				promoted = PromoteScalarSubqueryExpressionImpl(
					chk.then_expr, plan, binder, then_guard.get()) || promoted;
				if (chk.when_expr)
					running_guard = ConjoinGuardExprs(
						running_guard.get(), MakeIsNotTrueGuardExpr(chk.when_expr->Copy()));
			}
			if (c->else_expr)
				promoted = PromoteScalarSubqueryExpressionImpl(
					c->else_expr, plan, binder, running_guard.get()) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CAST:
			return PromoteScalarSubqueryExpressionImpl(
				static_cast<yaap::BoundCastExpression *>(expression.get())->child,
				plan, binder, active_guard);
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
			if (!subquery->subquery_plan)
				return false;
			if (subquery->sublink_type == 0 || subquery->sublink_type == 2)
			{
				if (!plan)
					plan = std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());
				std::unique_ptr<yaap::Expression> guard_expr;
				const bool mark_may_throw =
					!IsGuaranteedNonThrowingSubplan(subquery->subquery_plan.get()) ||
					(!subquery->children.empty() && !IsGuaranteedNonThrowingExpr(subquery->children[0].get()));
				if (active_guard != nullptr && mark_may_throw)
				{
					guard_expr = RewriteToProducedBinding(plan.get(), active_guard->Copy());
					if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
						throw yaap::UnsupportedQueryException(
							"Unsupported conditional mark subquery guard");
					InjectSubqueryBranchGuard(subquery->subquery_plan, *guard_expr);
				}
				auto join_plan = BuildDependentJoin(binder, std::move(plan), subquery, false);
				auto *join = static_cast<yaap::LogicalComparisonJoin *>(join_plan.get());
				if (!join->has_mark_index)
					return false;
				if (guard_expr != nullptr)
				{
					for (auto &cond : join->conditions)
						cond = WrapFilterWithGuardCase(*guard_expr, std::move(cond));
					if (join_plan->type == yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN)
						static_cast<yaap::LogicalDependentJoin *>(join_plan.get())->has_branch_guard = true;
				}
				expression = std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{join->mark_index, yaap::ProjectionIndex{0}},
					"subquery", "mark", LogicalType::Boolean());
				plan = std::move(join_plan);
				return true;
			}
			if (subquery->sublink_type != 3 &&
				subquery->sublink_type != 4 &&
				subquery->sublink_type != 5 &&
				subquery->sublink_type != static_cast<int>(ARRAY_SUBLINK))
				return false;

			auto outputs = CollectProducedOutputs(subquery->subquery_plan.get());
			const bool is_rowcompare = (subquery->sublink_type == static_cast<int>(ROWCOMPARE_SUBLINK));
			if (is_rowcompare ? (outputs.empty() || subquery->children.empty())
							  : (outputs.size() != 1))
				return false;

			std::unique_ptr<yaap::Expression> replacement_expr;
			if (is_rowcompare)
			{
				std::set<size_t> matched_outputs;
				bool had_invalid_param = false;
				replacement_expr = RewriteSubqueryParams(
					std::move(subquery->children[0]), outputs, matched_outputs, had_invalid_param);
				if (!replacement_expr || had_invalid_param || matched_outputs.size() != outputs.size())
					return false;
			}
			else
			{
				auto output = outputs.front();
				const LogicalType col_lt = output.logical_type.IsValid()
					? output.logical_type
					: expression->return_type;
				replacement_expr = std::make_unique<yaap::BoundColumnRefExpression>(
					output.binding, "subquery", output.name, col_lt);
			}

			auto subquery_plan = std::move(subquery->subquery_plan);

			if (!plan)
				plan = std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());

			const bool is_array_sublink =
				(subquery->sublink_type == static_cast<int>(ARRAY_SUBLINK));
			const bool need_branch_guard =
				active_guard != nullptr &&
				((!is_array_sublink && !IsSubqueryProvablyAtMostOneRow(subquery_plan.get())) ||
				 !IsGuaranteedNonThrowingSubplan(subquery_plan.get()));
			if (need_branch_guard)
			{
				auto guard_expr = RewriteToProducedBinding(plan.get(), active_guard->Copy());
				if (!guard_expr || ContainsUnmaterializedAggOrWindow(guard_expr.get()))
					throw yaap::UnsupportedQueryException(
						"Unsupported conditional scalar subquery guard");
				InjectSubqueryBranchGuard(subquery_plan, *guard_expr);
			}

			auto join = std::make_unique<yaap::LogicalDependentJoin>(yaap::JOIN_SINGLE);
			join->dependent = true;
			join->has_branch_guard = need_branch_guard;
			join->children.push_back(std::move(plan));
			join->children.push_back(std::move(subquery_plan));
			join->estimated_cardinality = join->children[0]->estimated_cardinality;
			std::set<size_t> left_tables;
			CollectOutputTables(join->children[0].get(), left_tables);
			join->correlated_columns = CollectCorrelatedColumnsFromPlan(join->children[1].get(), left_tables);
			if (!join->correlated_columns.empty())
			{
				join->perform_delim = true;
			}
			else
			{
				join->dependent = false;
				join->perform_delim = false;
				join->any_join = false;
				join->has_branch_guard = false;
				join->type = yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
			}
			plan = std::move(join);
			if (is_rowcompare)
				PromoteScalarSubqueryExpressionImpl(replacement_expr, plan, binder, active_guard);
			expression = std::move(replacement_expr);
			return true;
		}
		default:
			return false;
	}
}

bool
PromoteScalarSubqueryExpression(std::unique_ptr<yaap::Expression> &expression,
								std::unique_ptr<yaap::LogicalOperator> &plan,
								QueryBinder &binder)
{
	return PromoteScalarSubqueryExpressionImpl(expression, plan, binder, nullptr);
}

bool
PromoteScalarSubqueryExpressionWithGuard(std::unique_ptr<yaap::Expression> &expression,
										 std::unique_ptr<yaap::LogicalOperator> &plan,
										 QueryBinder &binder,
										 const yaap::Expression *active_guard)
{
	return PromoteScalarSubqueryExpressionImpl(expression, plan, binder, active_guard);
}

std::unique_ptr<yaap::LogicalOperator>
BindFilterWithSubqueries(QueryBinder &binder,
						 std::unique_ptr<yaap::LogicalOperator> plan,
						 std::unique_ptr<yaap::Expression> filter_expr,
						 bool allow_onetime_gate)
{
	std::vector<std::unique_ptr<yaap::Expression>> conjuncts;
	std::function<void(std::unique_ptr<yaap::Expression>)> flatten_and =
		[&](std::unique_ptr<yaap::Expression> expr) {
			if (expr && expr->type == yaap::ExpressionType::BOUND_CONJUNCTION &&
				static_cast<yaap::BoundConjunctionExpression *>(expr.get())->conjunction_kind == yaap::ConjunctionKind::AND)
			{
				for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expr.get())->children)
					flatten_and(std::move(ch));
				return;
			}
			if (expr)
				conjuncts.push_back(std::move(expr));
		};
	flatten_and(std::move(filter_expr));

	auto expr_has_subquery = [](auto &&self, const yaap::Expression *e) -> bool {
		if (!e)
			return false;
		if (e->type == yaap::ExpressionType::BOUND_SUBQUERY)
			return true;
		switch (e->type)
		{
			case yaap::ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
				for (const auto &ch : fn->children)
					if (self(self, ch.get()))
						return true;
				return self(self, fn->filter_expr.get());
			}
			case yaap::ExpressionType::BOUND_AGGREGATE:
			{
				const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(e);
				for (const auto &ch : agg->children)
					if (self(self, ch.get()))
						return true;
				if (self(self, agg->filter_expr.get()))
					return true;
				for (const auto &ok : agg->order_by)
					if (self(self, ok.expr.get()))
						return true;
				for (const auto &da : agg->direct_args)
					if (self(self, da.get()))
						return true;
				return false;
			}
			case yaap::ExpressionType::BOUND_CONJUNCTION:
				for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
					if (self(self, ch.get()))
						return true;
				return false;
			case yaap::ExpressionType::BOUND_CASE:
			{
				const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
				for (const auto &chk : c->case_checks)
					if (self(self, chk.when_expr.get()) || self(self, chk.then_expr.get()))
						return true;
				return self(self, c->else_expr.get());
			}
			case yaap::ExpressionType::BOUND_CAST:
				return self(self, static_cast<const yaap::BoundCastExpression *>(e)->child.get());
			default:
				return false;
		}
	};

	std::set<size_t> plan_tables;
	if (allow_onetime_gate && plan != nullptr)
		CollectOutputTables(plan.get(), plan_tables);

	auto expr_needs_per_row_eval = [&](auto &&self, const yaap::Expression *e) -> bool {
		if (!e)
			return false;
		switch (e->type)
		{
			case yaap::ExpressionType::BOUND_COLUMN_REF:
			case yaap::ExpressionType::BOUND_AGGREGATE:
				return true;
			case yaap::ExpressionType::BOUND_FUNCTION:
			{
				const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
				if (fn->winref != 0)
					return true;
				for (const auto &ch : fn->children)
					if (self(self, ch.get()))
						return true;
				return self(self, fn->filter_expr.get());
			}
			case yaap::ExpressionType::BOUND_SUBQUERY:
			{
				const auto *sq = static_cast<const yaap::BoundSubqueryExpression *>(e);
				for (const auto &ch : sq->children)
					if (self(self, ch.get()))
						return true;
				if (sq->subquery_plan &&
					!CollectCorrelatedColumnsFromPlan(sq->subquery_plan.get(), plan_tables).empty())
					return true;
				return false;
			}
			case yaap::ExpressionType::BOUND_CONJUNCTION:
				for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
					if (self(self, ch.get()))
						return true;
				return false;
			case yaap::ExpressionType::BOUND_CASE:
			{
				const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
				for (const auto &chk : c->case_checks)
					if (self(self, chk.when_expr.get()) || self(self, chk.then_expr.get()))
						return true;
				return self(self, c->else_expr.get());
			}
			case yaap::ExpressionType::BOUND_CAST:
				return self(self, static_cast<const yaap::BoundCastExpression *>(e)->child.get());
			default:
				return false;
		}
	};

	auto apply_subq_conjuncts = [&](std::unique_ptr<yaap::LogicalOperator> target_plan,
									std::vector<std::unique_ptr<yaap::Expression>> &subqs) {
		std::vector<std::unique_ptr<yaap::Expression>> rem;
		for (auto &ce : subqs)
		{
			auto *top_subq = ExtractTopLevelSubquery(ce.get());
			if (top_subq)
			{
				const bool negated = IsNotConjunction(ce.get());
				target_plan = BuildDependentJoin(binder, std::move(target_plan), top_subq, negated, true);
				continue;
			}
			if (!rem.empty())
			{
				auto filter = std::make_unique<yaap::LogicalFilter>();
				filter->expressions = std::move(rem);
				rem.clear();
				filter->children.push_back(std::move(target_plan));
				if (filter->children.size() == 1 && filter->children[0] != nullptr)
					filter->estimated_cardinality = filter->children[0]->estimated_cardinality;
				target_plan = std::move(filter);
			}
			PromoteScalarSubqueryExpression(ce, target_plan, binder);
			rem.push_back(std::move(ce));
		}
		if (!rem.empty())
		{
			auto filter = std::make_unique<yaap::LogicalFilter>();
			filter->expressions = std::move(rem);
			filter->children.push_back(std::move(target_plan));
			if (filter->children.size() == 1 && filter->children[0] != nullptr)
				filter->estimated_cardinality = filter->children[0]->estimated_cardinality;
			target_plan = std::move(filter);
		}
		return target_plan;
	};

	const bool can_use_onetime_gate =
		allow_onetime_gate &&
		plan != nullptr &&
		plan->type != yaap::LogicalOperatorType::LOGICAL_DUMMY;

	std::vector<std::unique_ptr<yaap::Expression>> onetime_pure_filters;
	std::vector<std::unique_ptr<yaap::Expression>> onetime_subq_conjuncts;
	std::vector<std::unique_ptr<yaap::Expression>> pure_filters;
	std::vector<std::unique_ptr<yaap::Expression>> subq_conjuncts;

	for (auto &ce : conjuncts)
	{
		const bool has_subq = expr_has_subquery(expr_has_subquery, ce.get());
		const bool is_onetime = can_use_onetime_gate &&
			!expr_needs_per_row_eval(expr_needs_per_row_eval, ce.get());
		if (has_subq)
		{
			if (is_onetime)
				onetime_subq_conjuncts.push_back(std::move(ce));
			else
				subq_conjuncts.push_back(std::move(ce));
		}
		else
		{
			/* Still expand any __deferred_* functions on pure conjuncts. */
			PromoteScalarSubqueryExpression(ce, plan, binder);
			if (is_onetime)
				onetime_pure_filters.push_back(std::move(ce));
			else
				pure_filters.push_back(std::move(ce));
		}
	}

	if (onetime_subq_conjuncts.empty() && !onetime_pure_filters.empty())
	{
		for (auto &op : onetime_pure_filters)
			pure_filters.push_back(std::move(op));
		onetime_pure_filters.clear();
	}

	if (!pure_filters.empty())
	{
		auto filter = std::make_unique<yaap::LogicalFilter>();
		filter->expressions = std::move(pure_filters);
		filter->children.push_back(std::move(plan));
		if (filter->children.size() == 1 && filter->children[0] != nullptr)
			filter->estimated_cardinality = filter->children[0]->estimated_cardinality;
		plan = std::move(filter);
	}

	plan = apply_subq_conjuncts(std::move(plan), subq_conjuncts);

	if (!onetime_subq_conjuncts.empty())
	{
		std::unique_ptr<yaap::LogicalOperator> gate_plan =
			std::make_unique<yaap::LogicalDummyScan>(binder.GenerateTableIndex());
		if (!onetime_pure_filters.empty())
		{
			auto gflt = std::make_unique<yaap::LogicalFilter>();
			gflt->estimated_cardinality = 1;
			gflt->expressions = std::move(onetime_pure_filters);
			gflt->children.push_back(std::move(gate_plan));
			gate_plan = std::move(gflt);
		}
		gate_plan = apply_subq_conjuncts(std::move(gate_plan), onetime_subq_conjuncts);
		auto gproj = std::make_unique<yaap::LogicalProjection>(binder.GenerateTableIndex());
		gproj->estimated_cardinality = 1;
		gproj->expressions.push_back(MakeTypedBoolConst(true));
		gproj->output_names.push_back("__yaap_onetime_gate");
		gproj->children.push_back(std::move(gate_plan));

		auto cp = std::make_unique<yaap::LogicalCrossProduct>();
		cp->estimated_cardinality = plan ? plan->estimated_cardinality : 1;
		cp->children.push_back(std::move(plan));
		cp->children.push_back(std::move(gproj));
		plan = std::move(cp);
	}
	return plan;
}

static bool
ExprHasDynamicProducedRef(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return false;
	switch (expr->type)
	{
		case yaap::ExpressionType::BOUND_COLUMN_REF:
		case yaap::ExpressionType::BOUND_AGGREGATE:
		case yaap::ExpressionType::BOUND_SUBQUERY:
			return true;
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->function_name == "__grouping_func")
				return true;
			if (ExprHasDynamicProducedRef(fn->filter_expr.get()))
				return true;
			for (const auto &c : fn->children)
			{
				if (ExprHasDynamicProducedRef(c.get()))
					return true;
			}
			return false;
		}
		case yaap::ExpressionType::BOUND_CAST:
			return ExprHasDynamicProducedRef(
				static_cast<const yaap::BoundCastExpression *>(expr)->child.get());
		case yaap::ExpressionType::BOUND_CASE:
		{
			const auto *ce = static_cast<const yaap::BoundCaseExpression *>(expr);
			for (const auto &chk : ce->case_checks)
			{
				if (ExprHasDynamicProducedRef(chk.when_expr.get()) ||
					ExprHasDynamicProducedRef(chk.then_expr.get()))
					return true;
			}
			return ExprHasDynamicProducedRef(ce->else_expr.get());
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			for (const auto &c : static_cast<const yaap::BoundConjunctionExpression *>(expr)->children)
			{
				if (ExprHasDynamicProducedRef(c.get()))
					return true;
			}
			return false;
		}
		default:
			return false;
	}
}

std::unique_ptr<yaap::Expression>
RewriteToProducedBinding(yaap::LogicalOperator *input,
						 std::unique_ptr<yaap::Expression> expression)
{
	if (!input || !expression || !ExprHasDynamicProducedRef(expression.get()))
		return expression;

	yaap::LogicalOperator *eff_input = SkipTransparentOperators(input);
	while (eff_input &&
		   ((eff_input->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
			 eff_input->children.size() == 2 && eff_input->children[1] != nullptr) ||
			(eff_input->type == yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE &&
			 eff_input->children.size() == 3 && eff_input->children[2] != nullptr)))
	{
		eff_input = SkipTransparentOperators(
			eff_input->type == yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE
				? eff_input->children[2].get()
				: eff_input->children[1].get());
	}

	if (ExprHasDynamicProducedRef(expression.get()))
	{
		const std::string raw_fp = ExpressionSemanticKey(expression.get());
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(eff_input);
			for (size_t idx = 0; idx < setop->output_semantic_keys.size() && idx < setop->output_names.size(); ++idx)
			{
				if (!setop->output_semantic_keys[idx].empty() && setop->output_semantic_keys[idx] == raw_fp)
				{
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
						"setop", setop->output_names[idx], expression->return_type);
				}
			}
		}
		else if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(eff_input);
			for (size_t idx = 0; idx < agg->groups.size(); ++idx)
			{
				if (ExpressionSemanticKey(agg->groups[idx].get()) == raw_fp ||
					(idx < agg->raw_group_keys.size() && agg->raw_group_keys[idx] == raw_fp))
				{
					auto *src = agg->groups[idx].get();
					auto *src_ref = (src && src->type == yaap::ExpressionType::BOUND_COLUMN_REF)
						? static_cast<yaap::BoundColumnRefExpression *>(src) : nullptr;
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg->group_index, yaap::ProjectionIndex{idx}},
						src_ref ? src_ref->table_name : "group",
						idx < agg->group_names.size() ? agg->group_names[idx]
							: (src_ref ? src_ref->column_name : DerivedColumnName(src, idx)),
						lt);
				}
			}
			for (size_t idx = 0; idx < agg->expressions.size(); ++idx)
			{
				if (ExpressionSemanticKey(agg->expressions[idx].get()) == raw_fp ||
					(idx < agg->raw_aggregate_keys.size() && agg->raw_aggregate_keys[idx] == raw_fp))
				{
					auto *src = agg->expressions[idx].get();
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{agg->aggregate_index, yaap::ProjectionIndex{idx}},
						"agg",
						idx < agg->aggregate_names.size() ? agg->aggregate_names[idx]
							: DerivedColumnName(src, idx),
						lt);
				}
			}
		}
		else if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
		{
			auto *proj = static_cast<yaap::LogicalProjection *>(eff_input);
			for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
			{
				if (ExpressionSemanticKey(proj->expressions[idx].get()) == raw_fp)
				{
					auto *src = proj->expressions[idx].get();
					const LogicalType lt = MergeRewrittenColumnType(
						src ? src->return_type : LogicalType::Invalid(), expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{proj->table_index, yaap::ProjectionIndex{idx}},
						DerivedTableName(src, "proj"),
						idx < proj->output_names.size() ? proj->output_names[idx]
							: DerivedColumnName(src, idx),
						lt);
				}
			}
		}
	}

	if (expression->type == yaap::ExpressionType::BOUND_FUNCTION)
	{
		auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
		for (auto &c : fn->children)
			c = RewriteToProducedBinding(input, std::move(c));
		if (fn->filter_expr)
			fn->filter_expr = RewriteToProducedBinding(input, std::move(fn->filter_expr));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_AGGREGATE)
	{
		auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
		for (auto &c : agg->children)
			c = RewriteToProducedBinding(input, std::move(c));
		if (agg->filter_expr)
			agg->filter_expr = RewriteToProducedBinding(input, std::move(agg->filter_expr));
		for (auto &ok : agg->order_by)
			ok.expr = RewriteToProducedBinding(input, std::move(ok.expr));
		for (auto &da : agg->direct_args)
			da = RewriteToProducedBinding(input, std::move(da));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		for (auto &c : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
	{
		auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
		for (auto &c : subquery->children)
			c = RewriteToProducedBinding(input, std::move(c));
		if (subquery->subquery_plan)
		{
			std::set<size_t> local_tables;
			std::function<void(const yaap::LogicalOperator *)> collect_local_tables =
				[&](const yaap::LogicalOperator *op) {
					if (!op)
						return;
					switch (op->type)
					{
						case yaap::LogicalOperatorType::LOGICAL_GET:
							local_tables.insert(static_cast<const yaap::LogicalGet *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_DUMMY:
							local_tables.insert(static_cast<const yaap::LogicalDummyScan *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_VALUES:
							local_tables.insert(static_cast<const yaap::LogicalValues *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
							local_tables.insert(static_cast<const yaap::LogicalProjection *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
						{
							const auto *agg = static_cast<const yaap::LogicalAggregate *>(op);
							local_tables.insert(agg->group_index.index);
							local_tables.insert(agg->aggregate_index.index);
							break;
						}
						case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
							local_tables.insert(static_cast<const yaap::LogicalSetOperation *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_DELIM_GET:
							local_tables.insert(static_cast<const yaap::LogicalDelimGet *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
							local_tables.insert(static_cast<const yaap::LogicalMaterializedCTE *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
						{
							const auto *rec = static_cast<const yaap::LogicalRecursiveCTE *>(op);
							local_tables.insert(rec->table_index.index);
							local_tables.insert(rec->working_table_index.index);
							break;
						}
						case yaap::LogicalOperatorType::LOGICAL_CTE_REF:
							local_tables.insert(static_cast<const yaap::LogicalCTERef *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_WINDOW:
							local_tables.insert(static_cast<const yaap::LogicalWindow *>(op)->table_index.index);
							break;
						case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
						case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
						case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
						{
							const auto *join = static_cast<const yaap::LogicalComparisonJoin *>(op);
							if (join->has_mark_index)
								local_tables.insert(join->mark_index.index);
							break;
						}
						default:
							break;
					}
					for (const auto &ch : op->children)
						collect_local_tables(ch.get());
				};
			collect_local_tables(subquery->subquery_plan.get());

			std::function<void(const yaap::Expression *, bool &, bool &)> inspect_refs =
				[&](const yaap::Expression *e, bool &has_local, bool &has_outer) {
					if (!e)
						return;
					switch (e->type)
					{
						case yaap::ExpressionType::BOUND_COLUMN_REF:
						{
							const auto *col = static_cast<const yaap::BoundColumnRefExpression *>(e);
							if (local_tables.find(col->binding.table_index.index) != local_tables.end())
								has_local = true;
							else
								has_outer = true;
							return;
						}
						case yaap::ExpressionType::BOUND_FUNCTION:
						{
							const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
							for (const auto &ch : fn->children)
								inspect_refs(ch.get(), has_local, has_outer);
							if (fn->filter_expr)
								inspect_refs(fn->filter_expr.get(), has_local, has_outer);
							return;
						}
						case yaap::ExpressionType::BOUND_AGGREGATE:
						{
							const auto *agg = static_cast<const yaap::BoundAggregateExpression *>(e);
							for (const auto &ch : agg->children)
								inspect_refs(ch.get(), has_local, has_outer);
							if (agg->filter_expr)
								inspect_refs(agg->filter_expr.get(), has_local, has_outer);
							for (const auto &ok : agg->order_by)
								inspect_refs(ok.expr.get(), has_local, has_outer);
							for (const auto &da : agg->direct_args)
								inspect_refs(da.get(), has_local, has_outer);
							return;
						}
						case yaap::ExpressionType::BOUND_CONJUNCTION:
							for (const auto &ch : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
								inspect_refs(ch.get(), has_local, has_outer);
							return;
						case yaap::ExpressionType::BOUND_CAST:
							inspect_refs(static_cast<const yaap::BoundCastExpression *>(e)->child.get(), has_local, has_outer);
							return;
						case yaap::ExpressionType::BOUND_CASE:
						{
							const auto *c = static_cast<const yaap::BoundCaseExpression *>(e);
							for (const auto &chk : c->case_checks)
							{
								inspect_refs(chk.when_expr.get(), has_local, has_outer);
								inspect_refs(chk.then_expr.get(), has_local, has_outer);
							}
							inspect_refs(c->else_expr.get(), has_local, has_outer);
							return;
						}
						default:
							return;
					}
				};

			std::function<void(std::unique_ptr<yaap::Expression> &)> rewrite_subplan_expr;
			std::function<void(yaap::LogicalOperator *)> rewrite_subplan_op;

			rewrite_subplan_expr = [&](std::unique_ptr<yaap::Expression> &e) {
				if (!e)
					return;
				bool has_local = false;
				bool has_outer = false;
				inspect_refs(e.get(), has_local, has_outer);
				if (!has_local && has_outer)
				{
					const std::string fp = ExpressionSemanticKey(e.get());
					if (auto rewritten = TryRewriteToProducedOutput(input, e.get(), fp))
					{
						e = std::move(rewritten);
						return;
					}
				}
				switch (e->type)
				{
					case yaap::ExpressionType::BOUND_FUNCTION:
					{
						auto *fn = static_cast<yaap::BoundFunctionExpression *>(e.get());
						for (auto &ch : fn->children)
							rewrite_subplan_expr(ch);
						if (fn->filter_expr)
							rewrite_subplan_expr(fn->filter_expr);
						break;
					}
					case yaap::ExpressionType::BOUND_AGGREGATE:
					{
						auto *agg = static_cast<yaap::BoundAggregateExpression *>(e.get());
						for (auto &ch : agg->children)
							rewrite_subplan_expr(ch);
						if (agg->filter_expr)
							rewrite_subplan_expr(agg->filter_expr);
						for (auto &ok : agg->order_by)
							rewrite_subplan_expr(ok.expr);
						for (auto &da : agg->direct_args)
							rewrite_subplan_expr(da);
						break;
					}
					case yaap::ExpressionType::BOUND_CONJUNCTION:
						for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(e.get())->children)
							rewrite_subplan_expr(ch);
						break;
					case yaap::ExpressionType::BOUND_CAST:
						rewrite_subplan_expr(static_cast<yaap::BoundCastExpression *>(e.get())->child);
						break;
					case yaap::ExpressionType::BOUND_CASE:
					{
						auto *c = static_cast<yaap::BoundCaseExpression *>(e.get());
						for (auto &chk : c->case_checks)
						{
							rewrite_subplan_expr(chk.when_expr);
							rewrite_subplan_expr(chk.then_expr);
						}
						rewrite_subplan_expr(c->else_expr);
						break;
					}
					case yaap::ExpressionType::BOUND_SUBQUERY:
					{
						auto *nested = static_cast<yaap::BoundSubqueryExpression *>(e.get());
						for (auto &ch : nested->children)
							rewrite_subplan_expr(ch);
						if (nested->subquery_plan)
						{
							collect_local_tables(nested->subquery_plan.get());
							rewrite_subplan_op(nested->subquery_plan.get());
						}
						break;
					}
					default:
						break;
				}
			};

			rewrite_subplan_op = [&](yaap::LogicalOperator *op) {
				if (!op)
					return;
				switch (op->type)
				{
					case yaap::LogicalOperatorType::LOGICAL_GET:
						for (auto &f : static_cast<yaap::LogicalGet *>(op)->filters)
							rewrite_subplan_expr(f);
						break;
					case yaap::LogicalOperatorType::LOGICAL_FILTER:
						for (auto &e : static_cast<yaap::LogicalFilter *>(op)->expressions)
							rewrite_subplan_expr(e);
						break;
					case yaap::LogicalOperatorType::LOGICAL_PROJECTION:
						for (auto &e : static_cast<yaap::LogicalProjection *>(op)->expressions)
							rewrite_subplan_expr(e);
						break;
					case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
					{
						auto *agg = static_cast<yaap::LogicalAggregate *>(op);
						for (auto &e : agg->groups)
							rewrite_subplan_expr(e);
						for (auto &e : agg->expressions)
							rewrite_subplan_expr(e);
						break;
					}
					case yaap::LogicalOperatorType::LOGICAL_DISTINCT:
						for (auto &e : static_cast<yaap::LogicalDistinct *>(op)->expressions)
							rewrite_subplan_expr(e);
						break;
					case yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
					case yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
					case yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN:
						for (auto &c : static_cast<yaap::LogicalComparisonJoin *>(op)->conditions)
							rewrite_subplan_expr(c);
						break;
					case yaap::LogicalOperatorType::LOGICAL_ORDER:
						for (auto &o : static_cast<yaap::LogicalOrder *>(op)->orders)
							rewrite_subplan_expr(o.expression);
						break;
					case yaap::LogicalOperatorType::LOGICAL_WINDOW:
					{
						auto *w = static_cast<yaap::LogicalWindow *>(op);
						for (auto &p : w->partitions)
							rewrite_subplan_expr(p);
						for (auto &o : w->orders)
							rewrite_subplan_expr(o.expression);
						for (auto &we : w->window_exprs)
						{
							for (auto &a : we.args)
								rewrite_subplan_expr(a);
							if (we.filter_expr)
								rewrite_subplan_expr(we.filter_expr);
						}
						break;
					}
					case yaap::LogicalOperatorType::LOGICAL_LIMIT:
					{
						auto *lim = static_cast<yaap::LogicalLimit *>(op);
						rewrite_subplan_expr(lim->limit_count);
						rewrite_subplan_expr(lim->limit_offset);
						break;
					}
					default:
						break;
				}
				for (auto &ch : op->children)
					rewrite_subplan_op(ch.get());
			};

			rewrite_subplan_op(subquery->subquery_plan.get());
		}
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CASE)
	{
		auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
		for (auto &chk : c->case_checks)
		{
			chk.when_expr = RewriteToProducedBinding(input, std::move(chk.when_expr));
			chk.then_expr = RewriteToProducedBinding(input, std::move(chk.then_expr));
		}
		if (c->else_expr)
			c->else_expr = RewriteToProducedBinding(input, std::move(c->else_expr));
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CAST)
	{
		auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
		cast->child = RewriteToProducedBinding(input, std::move(cast->child));
	}

	input = SkipTransparentOperators(input);
	std::string fingerprint = ExpressionSemanticKey(expression.get());

	if (input->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(input);
		for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
		{
			if (ExpressionSemanticKey(proj->expressions[idx].get()) == fingerprint)
			{
				auto *src = proj->expressions[idx].get();
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{proj->table_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(src, "proj"),
					idx < proj->output_names.size() ? proj->output_names[idx]
						: DerivedColumnName(src, idx),
					lt);
			}
		}
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		auto *agg = static_cast<yaap::LogicalAggregate *>(input);
		for (size_t idx = 0; idx < agg->groups.size(); ++idx)
		{
			if (ExpressionSemanticKey(agg->groups[idx].get()) == fingerprint ||
				(idx < agg->raw_group_keys.size() && agg->raw_group_keys[idx] == fingerprint))
			{
				auto *src = agg->groups[idx].get();
				auto *src_ref = (src && src->type == yaap::ExpressionType::BOUND_COLUMN_REF)
					? static_cast<yaap::BoundColumnRefExpression *>(src) : nullptr;
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg->group_index, yaap::ProjectionIndex{idx}},
					src_ref ? src_ref->table_name : "group",
					idx < agg->group_names.size() ? agg->group_names[idx]
						: (src_ref ? src_ref->column_name : DerivedColumnName(src, idx)),
					lt);
			}
		}
		for (size_t idx = 0; idx < agg->expressions.size(); ++idx)
		{
			if (ExpressionSemanticKey(agg->expressions[idx].get()) == fingerprint ||
				(idx < agg->raw_aggregate_keys.size() && agg->raw_aggregate_keys[idx] == fingerprint))
			{
				auto *src = agg->expressions[idx].get();
				const LogicalType lt = MergeRewrittenColumnType(
					src ? src->return_type : LogicalType::Invalid(), expression->return_type);
				return std::make_unique<yaap::BoundColumnRefExpression>(
					yaap::ColumnBinding{agg->aggregate_index, yaap::ProjectionIndex{idx}},
					"agg",
					idx < agg->aggregate_names.size() ? agg->aggregate_names[idx]
						: DerivedColumnName(src, idx),
					lt);
			}
		}
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
	{
		auto expr_or_key_match = [](const yaap::Expression *lhs,
									const yaap::Expression *rhs,
									const std::string &raw_key = std::string()) -> bool {
			if (lhs == nullptr || rhs == nullptr)
				return lhs == nullptr && rhs == nullptr;
			if (lhs->Equals(*rhs))
				return true;
			const std::string rkey = ExpressionSemanticKey(const_cast<yaap::Expression *>(rhs));
			if (ExpressionSemanticKey(const_cast<yaap::Expression *>(lhs)) == rkey)
				return true;
			return !raw_key.empty() && raw_key == rkey;
		};

		auto *top_window = static_cast<yaap::LogicalWindow *>(input);
		yaap::LogicalOperator *fallback_child =
			(top_window->children.size() == 1 && top_window->children[0] != nullptr)
				? top_window->children[0].get()
				: nullptr;

		if (expression->type == yaap::ExpressionType::BOUND_FUNCTION)
		{
			auto *function = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			yaap::LogicalOperator *cur = input;
			while (cur != nullptr)
			{
				cur = SkipTransparentOperators(cur);
				if (cur == nullptr)
					break;
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
				{
					auto *window = static_cast<yaap::LogicalWindow *>(cur);
					for (size_t idx = 0; idx < window->function_names.size(); ++idx)
					{
						const bool winref_ok =
							(window->winref == 0 || function->winref == 0 || function->winref == window->winref);
						if (!winref_ok || window->function_names[idx] != function->function_name)
							continue;
						bool args_match = false;
						if (idx < window->window_exprs.size())
						{
							const auto &wexpr = window->window_exprs[idx];
							if (wexpr.args.size() == function->children.size() &&
								(wexpr.filter_expr == nullptr) == (function->filter_expr == nullptr))
							{
								args_match = true;
								for (size_t a = 0; a < wexpr.args.size(); ++a)
								{
									const std::string raw_arg_k =
										a < wexpr.raw_arg_keys.size() ? wexpr.raw_arg_keys[a] : std::string();
									if (!expr_or_key_match(wexpr.args[a].get(), function->children[a].get(), raw_arg_k))
									{
										args_match = false;
										break;
									}
								}
								if (args_match && wexpr.filter_expr != nullptr &&
									!expr_or_key_match(wexpr.filter_expr.get(), function->filter_expr.get(), wexpr.raw_filter_key))
								{
									args_match = false;
								}
							}
						}
						else
						{
							args_match = function->children.empty() && function->filter_expr == nullptr;
						}
						if (args_match)
						{
							const LogicalType lt = MergeRewrittenColumnType(
								idx < window->window_exprs.size()
									? window->window_exprs[idx].return_type
									: LogicalType::Invalid(),
								expression->return_type);
							return std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{window->table_index, yaap::ProjectionIndex{idx}},
								"window",
								idx < window->output_names.size()
									? window->output_names[idx] : "window" + std::to_string(idx + 1),
								lt);
						}
					}
					cur = (window->children.size() == 1 && window->children[0] != nullptr)
						? window->children[0].get()
						: nullptr;
					continue;
				}
				if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
					cur->type == yaap::LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
					cur->type == yaap::LogicalOperatorType::LOGICAL_DELIM_JOIN)
				{
					auto *join = static_cast<yaap::LogicalComparisonJoin *>(cur);
					if ((join->join_type == yaap::JOIN_MARK ||
						 join->join_type == yaap::JOIN_SINGLE ||
						 join->join_type == yaap::JOIN_SEMI ||
						 join->join_type == yaap::JOIN_ANTI) &&
						!join->children.empty() && join->children[0] != nullptr)
					{
						cur = join->children[0].get();
						continue;
					}
				}
				break;
			}
		}
		if (fallback_child != nullptr)
			return RewriteToProducedBinding(fallback_child, std::move(expression));
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
		input->children.size() == 2 && input->children[1] != nullptr)
		return RewriteToProducedBinding(input->children[1].get(), std::move(expression));

	if (input->type == yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE &&
		input->children.size() == 3 && input->children[2] != nullptr)
		return RewriteToProducedBinding(input->children[2].get(), std::move(expression));

	if (input->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT &&
		input->children.size() == 1 && input->children[0] != nullptr)
		return RewriteToProducedBinding(input->children[0].get(), std::move(expression));

	auto is_setop_chain = [](yaap::LogicalOperator *node) -> bool {
		auto *eff = SkipTransparentOperators(node);
		if (eff == nullptr)
			return false;
		if (eff->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
			return true;
		if (eff->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
		{
			auto *j = static_cast<yaap::LogicalComparisonJoin *>(eff);
			return j->join_type == yaap::JOIN_SEMI || j->join_type == yaap::JOIN_ANTI;
		}
		return false;
	};

	if (input->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		input->children.size() == 2 && input->children[0] != nullptr)
	{
		auto *join = static_cast<yaap::LogicalComparisonJoin *>(input);
		if ((join->join_type == yaap::JOIN_SEMI || join->join_type == yaap::JOIN_ANTI) &&
			is_setop_chain(input->children[0].get()))
			return RewriteToProducedBinding(input->children[0].get(), std::move(expression));
	}

	if (input->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
	{
		auto *setop = static_cast<yaap::LogicalSetOperation *>(input);
		if (input->children.size() == 2)
		{
			if (is_setop_chain(input->children[0].get()))
			{
				expression = RewriteToProducedBinding(input->children[0].get(), std::move(expression));
				fingerprint = ExpressionSemanticKey(expression.get());
			}
			if (is_setop_chain(input->children[1].get()))
			{
				expression = RewriteToProducedBinding(input->children[1].get(), std::move(expression));
				fingerprint = ExpressionSemanticKey(expression.get());
			}
			auto left_outputs = CollectProducedOutputs(input->children[0].get());
			auto right_outputs = CollectProducedOutputs(input->children[1].get());
			if (expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
			{
				auto *column = static_cast<yaap::BoundColumnRefExpression *>(expression.get());
				for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
				{
					const bool ml = idx < left_outputs.size() &&
						SameBinding(left_outputs[idx].binding, column->binding);
					const bool mr = idx < right_outputs.size() &&
						SameBinding(right_outputs[idx].binding, column->binding);
					if (ml || mr)
					{
						const LogicalType lt = MergeRewrittenColumnType(
							idx < left_outputs.size()
								? left_outputs[idx].logical_type
								: LogicalType::Invalid(),
							expression->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
							"setop", setop->output_names[idx], lt);
					}
				}
			}
			for (size_t idx = 0; idx < left_outputs.size() && idx < setop->output_names.size(); ++idx)
			{
				yaap::BoundColumnRefExpression lprobe(
					left_outputs[idx].binding, "setop_child", left_outputs[idx].name);
				if (ExpressionSemanticKey(&lprobe) == fingerprint)
				{
					const LogicalType lt = MergeRewrittenColumnType(
						left_outputs[idx].logical_type, expression->return_type);
					return std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
						"setop", setop->output_names[idx], lt);
				}
				if (idx < right_outputs.size())
				{
					yaap::BoundColumnRefExpression rprobe(
						right_outputs[idx].binding, "setop_child", right_outputs[idx].name);
					if (ExpressionSemanticKey(&rprobe) == fingerprint)
					{
						const LogicalType lt = MergeRewrittenColumnType(
							left_outputs[idx].logical_type, expression->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
							"setop", setop->output_names[idx], lt);
					}
				}
			}
		}
	}

	if (auto produced = TryRewriteToProducedOutput(input, expression.get(), fingerprint))
		return produced;

	return expression;
}

std::unique_ptr<yaap::LogicalOperator>
WrapArraySublinkPlan(QueryBinder &binder,
					 std::unique_ptr<yaap::LogicalOperator> sub_plan,
					 const LogicalType &sublink_lt,
					 std::unique_ptr<yaap::BoundConstantExpression> empty_arr_const)
{
	if (!sub_plan || !empty_arr_const)
		throw yaap::UnsupportedQueryException("Invalid ARRAY_SUBLINK plan");

	auto outputs = CollectProducedOutputs(sub_plan.get());
	if (outputs.size() != 1)
		throw yaap::UnsupportedQueryException("ARRAY(SELECT ...) subquery must return 1 column");

	auto convert_orders = [](const std::vector<yaap::OrderByNode> &orders, bool clone) {
		std::vector<yaap::AggregateOrderKey> out;
		out.reserve(orders.size());
		for (const auto &ord : orders)
		{
			auto expr = clone
				? (ord.expression ? ord.expression->Copy() : nullptr)
				: std::move(const_cast<yaap::OrderByNode &>(ord).expression);
			const uint32_t coll_tag = expr ? expr->return_type.collation_tag : 0u;
			out.push_back(yaap::AggregateOrderKey{
				std::move(expr), ord.ascending, ord.nulls_first, coll_tag});
		}
		return out;
	};

	auto make_output_col_ref = [&]() {
		const auto &o = outputs.front();
		const LogicalType lt = o.logical_type.IsValid() ? o.logical_type : LogicalType::Invalid();
		auto ref = std::make_unique<yaap::BoundColumnRefExpression>(
			o.binding, o.table_name.empty() ? "array_subq" : o.table_name, o.name, lt);
		ref->not_null = o.not_null;
		return ref;
	};

	std::unique_ptr<yaap::Expression> val_expr;
	std::vector<yaap::AggregateOrderKey> agg_order_by;
	std::unique_ptr<yaap::LogicalOperator> agg_input;

	if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_ORDER &&
		sub_plan->children.size() == 1)
	{
		auto *ord = static_cast<yaap::LogicalOrder *>(sub_plan.get());
		agg_order_by = convert_orders(ord->orders, false);
		agg_input = std::move(ord->children[0]);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<yaap::LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER &&
			 sub_plan->children[0]->children.size() == 1)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<yaap::LogicalOrder *>(proj->children[0].get());
		agg_order_by = convert_orders(ord->orders, false);
		val_expr = std::move(proj->expressions[0]);
		agg_input = std::move(ord->children[0]);
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *ord = static_cast<yaap::LogicalOrder *>(sub_plan->children[0].get());
		agg_order_by = convert_orders(ord->orders, true);
		agg_input = std::move(sub_plan);
		val_expr = make_output_col_ref();
	}
	else if (sub_plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION &&
			 sub_plan->children.size() == 1 &&
			 static_cast<yaap::LogicalProjection *>(sub_plan.get())->expressions.size() == 1 &&
			 sub_plan->children[0] != nullptr &&
			 sub_plan->children[0]->type == yaap::LogicalOperatorType::LOGICAL_LIMIT &&
			 sub_plan->children[0]->children.size() == 1 &&
			 sub_plan->children[0]->children[0] != nullptr &&
			 sub_plan->children[0]->children[0]->type == yaap::LogicalOperatorType::LOGICAL_ORDER)
	{
		auto *proj = static_cast<yaap::LogicalProjection *>(sub_plan.get());
		auto *ord = static_cast<yaap::LogicalOrder *>(proj->children[0]->children[0].get());
		agg_order_by = convert_orders(ord->orders, true);
		val_expr = std::move(proj->expressions[0]);
		agg_input = std::move(proj->children[0]);
	}
	else
	{
		agg_input = std::move(sub_plan);
		val_expr = make_output_col_ref();
	}

	if (!val_expr || !val_expr->return_type.IsValid() || !val_expr->return_type.IsPassThroughSafe())
		throw yaap::UnsupportedQueryException("Unsupported ARRAY_SUBLINK element expression type");

	bool found_agg = false;
	yaap::core::BoundAggregateFunction bound_agg =
		yaap::core::AggregateRegistry::Instance().Resolve(
			"array_agg", {val_expr->return_type}, false, sublink_lt, &found_agg);
	if (!found_agg || !bound_agg.IsValid())
		throw yaap::UnsupportedQueryException("Failed to resolve array_agg for ARRAY_SUBLINK");

	auto agg_fn = std::make_unique<yaap::BoundAggregateExpression>(
		"array_agg", std::move(bound_agg), false, sublink_lt);
	agg_fn->children.push_back(std::move(val_expr));
	agg_fn->order_by = std::move(agg_order_by);

	auto agg_op = std::make_unique<yaap::LogicalAggregate>(
		binder.GenerateTableIndex(), binder.GenerateTableIndex());
	agg_op->estimated_cardinality = 1;
	agg_op->aggregate_names.push_back("array_agg");
	agg_op->expressions.push_back(std::move(agg_fn));
	agg_op->children.push_back(std::move(agg_input));

	auto agg_ref = std::make_unique<yaap::BoundColumnRefExpression>(
		yaap::ColumnBinding{agg_op->aggregate_index, yaap::ProjectionIndex{0}},
		"agg",
		"array_agg",
		sublink_lt);

	auto coal_bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		yaap::core::NativeKernelId::kCoalesce, "coalesce", {sublink_lt, sublink_lt}, sublink_lt);
	auto coal_fn = std::make_unique<yaap::BoundFunctionExpression>(
		"coalesce", std::move(coal_bf), sublink_lt);
	coal_fn->children.push_back(std::move(agg_ref));
	coal_fn->children.push_back(std::move(empty_arr_const));

	auto out_proj = std::make_unique<yaap::LogicalProjection>(binder.GenerateTableIndex());
	out_proj->estimated_cardinality = 1;
	out_proj->output_names.push_back("array");
	out_proj->expressions.push_back(std::move(coal_fn));
	out_proj->children.push_back(std::move(agg_op));
	return out_proj;
}

}  // namespace binder_detail


}  // namespace yaap::postgres
