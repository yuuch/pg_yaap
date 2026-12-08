#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

int
MapPGJoinType(::JoinType join_type)
{
	switch (join_type)
	{
		case ::JOIN_INNER: return yaap::JOIN_INNER;
		case ::JOIN_LEFT:  return yaap::JOIN_LEFT;
		case ::JOIN_FULL:  return yaap::JOIN_FULL;
		case ::JOIN_RIGHT: return yaap::JOIN_RIGHT;
		case ::JOIN_SEMI:  return yaap::JOIN_SEMI;
		case ::JOIN_ANTI:  return yaap::JOIN_ANTI;
		default:
			throw yaap::UnsupportedQueryException("Unsupported PostgreSQL join type");
	}
}

void
CollectRtIndexesInFromNode(::Node *pg_node, std::set<int> &out)
{
	if (pg_node == nullptr)
		return;
	if (IsA(pg_node, RangeTblRef))
	{
		out.insert(reinterpret_cast<const RangeTblRef *>(pg_node)->rtindex);
		return;
	}
	if (IsA(pg_node, FromExpr))
	{
		const auto *fexpr = reinterpret_cast<const FromExpr *>(pg_node);
		ListCell *lc;
		foreach(lc, fexpr->fromlist)
			CollectRtIndexesInFromNode(static_cast<::Node *>(lfirst(lc)), out);
		return;
	}
	if (IsA(pg_node, JoinExpr))
	{
		const auto *jexpr = reinterpret_cast<const JoinExpr *>(pg_node);
		CollectRtIndexesInFromNode(jexpr->larg, out);
		CollectRtIndexesInFromNode(jexpr->rarg, out);
		return;
	}
}

void
MarkOuterJoinNullableRtes(const ::JoinExpr *jexpr, std::set<int> &nullable_rtis)
{
	if (jexpr == nullptr)
		return;
	if (jexpr->jointype == ::JOIN_LEFT || jexpr->jointype == ::JOIN_FULL)
		CollectRtIndexesInFromNode(jexpr->rarg, nullable_rtis);
	if (jexpr->jointype == ::JOIN_RIGHT || jexpr->jointype == ::JOIN_FULL)
		CollectRtIndexesInFromNode(jexpr->larg, nullable_rtis);
}

struct ProducedOutput {
	yaap::ColumnBinding binding;
	std::string name;
	std::string semantic_key;
	std::string table_name;
	bool has_source_binding = false;
	bool not_null = false;
	LogicalType logical_type = LogicalType::Invalid();
	yaap::ColumnBinding source_binding{yaap::TableIndex{0}, yaap::ProjectionIndex{0}};
};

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

std::vector<TargetEntry *>
CollectExtraProjJunkTargetEntries(::Query *pg_query)
{
	std::vector<TargetEntry *> junk;
	if (pg_query == nullptr || pg_query->targetList == nullptr)
		return junk;
	if (!pg_query->hasDistinctOn &&
		!(pg_query->sortClause != nullptr && pg_query->distinctClause == nullptr))
		return junk;

	auto append_junk_from = [&](List *clauses) {
		ListCell *lc = nullptr;
		foreach(lc, clauses)
		{
			auto *sgc = reinterpret_cast<SortGroupClause *>(lfirst(lc));
			auto *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (tle == nullptr || !tle->resjunk)
				continue;
			bool dup = false;
			for (TargetEntry *prev : junk)
			{
				if (prev == tle) { dup = true; break; }
			}
			if (!dup)
				junk.push_back(tle);
		}
	};

	if (pg_query->hasDistinctOn && pg_query->distinctClause != nullptr)
		append_junk_from(pg_query->distinctClause);
	if (pg_query->sortClause != nullptr)
		append_junk_from(pg_query->sortClause);
	return junk;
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

bool
SameBinding(yaap::ColumnBinding left, yaap::ColumnBinding right)
{
	return left.table_index.index == right.table_index.index &&
		   left.column_index.index == right.column_index.index;
}

yaap::LogicalOperator *SkipTransparentOperators(yaap::LogicalOperator *input);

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

bool
TryResolveTargetListBinding(::Query *pg_query,
							TargetEntry *target_entry,
							yaap::LogicalOperator *input,
							std::unique_ptr<yaap::Expression> &out_expression)
{
	if (pg_query == nullptr || target_entry == nullptr || input == nullptr)
		return false;

	auto *producer = SkipTransparentOperators(input);
	if (producer == nullptr || producer->type != yaap::LogicalOperatorType::LOGICAL_PROJECTION)
		return false;

	auto *projection = static_cast<yaap::LogicalProjection *>(producer);
	size_t projected_idx = 0;
	ListCell *lc = nullptr;
	foreach(lc, pg_query->targetList)
	{
		auto *candidate = reinterpret_cast<TargetEntry *>(lfirst(lc));
		if (candidate == nullptr || candidate->resjunk)
			continue;
		if (candidate == target_entry)
		{
			if (projected_idx >= projection->output_names.size() ||
				projected_idx >= projection->expressions.size())
				return false;
			out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{projected_idx}},
				"proj",
				projection->output_names[projected_idx],
				projection->expressions[projected_idx]->return_type);
			return true;
		}
		++projected_idx;
	}
	if (target_entry->resjunk)
	{
		const auto extra_junk = CollectExtraProjJunkTargetEntries(pg_query);
		for (size_t j = 0; j < extra_junk.size(); ++j)
		{
			if (extra_junk[j] == target_entry)
			{
				const size_t idx = projected_idx + j;
				if (idx < projection->output_names.size() &&
					idx < projection->expressions.size())
				{
					out_expression = std::make_unique<yaap::BoundColumnRefExpression>(
						yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
						"proj",
						projection->output_names[idx],
						projection->expressions[idx]->return_type);
					return true;
				}
				return false;
			}
		}
	}
	return false;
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
CollectCorrelatedColumnsFromPlan(yaap::LogicalOperator *op,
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
		CollectCorrelatedColumnsFromPlan(ch.get(), allowed_tables, bindings, seen);
}

std::vector<yaap::ColumnBinding>
CollectCorrelatedColumnsFromPlan(yaap::LogicalOperator *op, const std::set<size_t> &allowed_tables)
{
	std::vector<yaap::ColumnBinding> bindings;
	std::set<std::pair<size_t, size_t>> seen;
	CollectCorrelatedColumnsFromPlan(op, allowed_tables, bindings, seen);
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
	if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
		return static_cast<yaap::BoundSubqueryExpression *>(expression);
	if (IsNotConjunction(expression))
	{
		auto *conj = static_cast<yaap::BoundConjunctionExpression *>(expression);
		if (conj->children[0] &&
			conj->children[0]->type == yaap::ExpressionType::BOUND_SUBQUERY)
			return static_cast<yaap::BoundSubqueryExpression *>(conj->children[0].get());
	}
	return nullptr;
}

std::unique_ptr<yaap::Expression>
RewriteSubqueryParams(std::unique_ptr<yaap::Expression> expression,
					  const std::vector<ProducedOutput> &outputs,
					  size_t &output_index)
{
	if (!expression)
		return nullptr;
	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			for (auto &ch : fn->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			if (fn->filter_expr)
				fn->filter_expr = RewriteSubqueryParams(std::move(fn->filter_expr), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_AGGREGATE:
		{
			auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
			for (auto &ch : agg->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			if (agg->filter_expr)
				agg->filter_expr = RewriteSubqueryParams(std::move(agg->filter_expr), outputs, output_index);
			for (auto &ok : agg->order_by)
				ok.expr = RewriteSubqueryParams(std::move(ok.expr), outputs, output_index);
			for (auto &da : agg->direct_args)
				da = RewriteSubqueryParams(std::move(da), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
			for (auto &ch : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_SUBQUERY:
			for (auto &ch : static_cast<yaap::BoundSubqueryExpression *>(expression.get())->children)
				ch = RewriteSubqueryParams(std::move(ch), outputs, output_index);
			return expression;
		case yaap::ExpressionType::BOUND_CASE:
		{
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				chk.when_expr = RewriteSubqueryParams(std::move(chk.when_expr), outputs, output_index);
				chk.then_expr = RewriteSubqueryParams(std::move(chk.then_expr), outputs, output_index);
			}
			if (c->else_expr)
				c->else_expr = RewriteSubqueryParams(std::move(c->else_expr), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CAST:
		{
			auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
			cast->child = RewriteSubqueryParams(std::move(cast->child), outputs, output_index);
			return expression;
		}
		case yaap::ExpressionType::BOUND_CONSTANT:
		{
			auto *c = static_cast<yaap::BoundConstantExpression *>(expression.get());
			if (!c->IsNull() && c->Text().rfind("param$", 0) == 0 && output_index < outputs.size())
			{
				const auto &output = outputs[output_index++];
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
			size_t output_index = 0;
			auto condition = RewriteSubqueryParams(std::move(subquery->children[0]), outputs, output_index);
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
			ss << "col:" << column->table_name << "." << column->column_name;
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
			ss << "subquery:" << subquery->sublink_name << "(";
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

bool
PromoteScalarSubqueryExpression(std::unique_ptr<yaap::Expression> &expression,
								std::unique_ptr<yaap::LogicalOperator> &plan,
								QueryBinder &binder)
{
	if (!expression)
		return false;

	switch (expression->type)
	{
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			bool promoted = false;
			auto *fn = static_cast<yaap::BoundFunctionExpression *>(expression.get());
			for (auto &c : fn->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			if (fn->filter_expr)
				promoted = PromoteScalarSubqueryExpression(fn->filter_expr, plan, binder) || promoted;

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
			for (auto &c : agg->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			if (agg->filter_expr)
				promoted = PromoteScalarSubqueryExpression(agg->filter_expr, plan, binder) || promoted;
			for (auto &ok : agg->order_by)
				promoted = PromoteScalarSubqueryExpression(ok.expr, plan, binder) || promoted;
			for (auto &da : agg->direct_args)
				promoted = PromoteScalarSubqueryExpression(da, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CONJUNCTION:
		{
			bool promoted = false;
			for (auto &c : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
				promoted = PromoteScalarSubqueryExpression(c, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CASE:
		{
			bool promoted = false;
			auto *c = static_cast<yaap::BoundCaseExpression *>(expression.get());
			for (auto &chk : c->case_checks)
			{
				promoted = PromoteScalarSubqueryExpression(chk.when_expr, plan, binder) || promoted;
				promoted = PromoteScalarSubqueryExpression(chk.then_expr, plan, binder) || promoted;
			}
			if (c->else_expr)
				promoted = PromoteScalarSubqueryExpression(c->else_expr, plan, binder) || promoted;
			return promoted;
		}
		case yaap::ExpressionType::BOUND_CAST:
			return PromoteScalarSubqueryExpression(
				static_cast<yaap::BoundCastExpression *>(expression.get())->child, plan, binder);
		case yaap::ExpressionType::BOUND_SUBQUERY:
		{
			auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
			if (!subquery->subquery_plan)
				return false;
			if (subquery->sublink_type == 0 || subquery->sublink_type == 2)
			{
				auto join_plan = BuildDependentJoin(binder, std::move(plan), subquery, false);
				auto *join = static_cast<yaap::LogicalComparisonJoin *>(join_plan.get());
				if (!join->has_mark_index)
					return false;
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
			if (outputs.size() != 1)
				return false;

			auto subquery_plan = std::move(subquery->subquery_plan);
			auto output = outputs.front();
			const LogicalType col_lt = output.logical_type.IsValid()
				? output.logical_type
				: expression->return_type;
			expression = std::make_unique<yaap::BoundColumnRefExpression>(
				output.binding, "subquery", output.name, col_lt);

			if (!plan)
			{
				plan = std::move(subquery_plan);
				return true;
			}

			auto join = std::make_unique<yaap::LogicalDependentJoin>(yaap::JOIN_SINGLE);
			join->dependent = true;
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
				join->type = yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN;
			}
			plan = std::move(join);
			return true;
		}
		default:
			return false;
	}
}

std::unique_ptr<yaap::LogicalOperator>
BindFilterWithSubqueries(QueryBinder &binder,
						 std::unique_ptr<yaap::LogicalOperator> plan,
						 std::unique_ptr<yaap::Expression> filter_expr)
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

	std::vector<std::unique_ptr<yaap::Expression>> remaining_filters;
	for (auto &ce : conjuncts)
	{
		auto *top_subq = ExtractTopLevelSubquery(ce.get());
		if (top_subq)
		{
			const bool negated = IsNotConjunction(ce.get());
			plan = BuildDependentJoin(binder, std::move(plan), top_subq, negated, true);
			continue;
		}
		PromoteScalarSubqueryExpression(ce, plan, binder);
		remaining_filters.push_back(std::move(ce));
	}
	if (!remaining_filters.empty())
	{
		auto filter = std::make_unique<yaap::LogicalFilter>();
		filter->expressions = std::move(remaining_filters);
		filter->children.push_back(std::move(plan));
		if (filter->children.size() == 1 && filter->children[0] != nullptr)
			filter->estimated_cardinality = filter->children[0]->estimated_cardinality;
		plan = std::move(filter);
	}
	return plan;
}

std::unique_ptr<yaap::Expression>
RewriteToProducedBinding(yaap::LogicalOperator *input,
						 std::unique_ptr<yaap::Expression> expression)
{
	if (!input || !expression)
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
									if (!expr_or_key_match(wexpr.args[a].get(), function->children[a].get()))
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

QueryBinder::QueryBinder(TypeRegistry &type_registry,
						 QueryBinder *parent,
						 ::ParamListInfoData *bound_params)
	: type_registry_(type_registry),
	  parent_(parent),
	  bound_params_(parent != nullptr ? parent->bound_params_ : bound_params),
	  referenced_relids_(parent != nullptr ? parent->referenced_relids_ : &owned_referenced_relids_),
	  uses_temp_table_(parent != nullptr ? parent->uses_temp_table_ : &owned_uses_temp_table_)
{
	if (parent_ != nullptr)
		active_recursive_ctes_ = parent_->active_recursive_ctes_;
}

QueryBinder
QueryBinder::MakeUncorrelatedSubBinder()
{
	QueryBinder sub(type_registry_, nullptr, bound_params_);
	sub.referenced_relids_ = referenced_relids_;
	sub.uses_temp_table_ = uses_temp_table_;
	sub.next_table_index_ = next_table_index_;
	sub.cte_scopes_ = cte_scopes_;
	sub.active_recursive_ctes_ = active_recursive_ctes_;
	return sub;
}

void
QueryBinder::ValidateRtable(::List *rtable)
{
	ListCell *rte_check_lc = nullptr;
	foreach(rte_check_lc, rtable)
	{
		auto *rte = static_cast<RangeTblEntry *>(lfirst(rte_check_lc));
		if (!rte)
			continue;
		if (rte->securityQuals != NIL)
			throw yaap::UnsupportedQueryException("Unsupported query shape: RTE securityQuals present");
		if (rte->security_barrier)
			throw yaap::UnsupportedQueryException("Unsupported query shape: security_barrier view");
		if (rte->tablesample != nullptr && rte->rtekind != RTE_RELATION)
			throw yaap::UnsupportedQueryException("Unsupported query shape: TABLESAMPLE on non-relation RTE");
		if (rte->lateral && rte->rtekind != RTE_SUBQUERY)
			throw yaap::UnsupportedQueryException("Unsupported query shape: LATERAL RTE");
		if (rte->rtekind == RTE_RELATION && OidIsValid(rte->relid))
			RecordReferencedRelid(static_cast<uint32_t>(rte->relid));
	}
}

void
QueryBinder::RecordReferencedRelid(uint32_t relid)
{
	if (relid == 0 || referenced_relids_ == nullptr)
		return;
	if (std::find(referenced_relids_->begin(), referenced_relids_->end(), relid) == referenced_relids_->end())
		referenced_relids_->push_back(relid);
}

::RangeTblEntry *
QueryBinder::GetRte(int rtindex)
{
	if (rtindex <= 0 || rtable_ == nullptr || rtindex > list_length(rtable_))
		throw yaap::UnsupportedQueryException("Var references invalid range table index");
	return static_cast<::RangeTblEntry *>(list_nth(rtable_, rtindex - 1));
}

::RangeTblEntry *
QueryBinder::GetRte(::Var *var)
{
	if (!var)
		throw yaap::UnsupportedQueryException("Null Var in GetRte");
	if (var->varlevelsup == 0)
		return GetRte(var->varno);
	if (!parent_)
		throw yaap::UnsupportedQueryException("Outer query reference without parent QueryBinder");
	Var outer = *var;
	outer.varlevelsup -= 1;
	return parent_->GetRte(&outer);
}

std::string
QueryBinder::GetRteName(int rtindex)
{
	RangeTblEntry *rte = GetRte(rtindex);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(rtindex);
}

std::string
QueryBinder::GetRteName(::Var *var)
{
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->aliasname)
		return rte->eref->aliasname;
	return "rt" + std::to_string(var->varno);
}

std::string
QueryBinder::GetColumnName(::Var *var)
{
	if (var->varattno <= 0)
		throw yaap::UnsupportedQueryException("Unsupported system or whole-row column reference");
	RangeTblEntry *rte = GetRte(var);
	if (rte->eref && rte->eref->colnames && var->varattno <= list_length(rte->eref->colnames))
	{
		Node *col_name = static_cast<Node *>(list_nth(rte->eref->colnames, var->varattno - 1));
		if (col_name != nullptr)
			return strVal(col_name);
	}
	return "col" + std::to_string(var->varattno);
}

yaap::TableIndex
QueryBinder::GenerateTableIndex()
{
	return yaap::TableIndex{next_table_index_++};
}

yaap::ColumnBinding
QueryBinder::BindBaseColumn(::Var *var)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
			return entry.binding;
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->BindBaseColumn(&outer);
	}
	throw yaap::UnsupportedQueryException("Var references range table entry before it is bound");
}

yaap::ColumnBinding
QueryBinder::GetBaseColumnBinding(::Var *var)
{
	return BindBaseColumn(var);
}

bool
QueryBinder::TryLookupRegisteredColumnType(::Var *var, yaap::core::LogicalType &out_lt)
{
	PgBindingKey key{static_cast<int>(var->varlevelsup), var->varno, var->varattno};
	for (const auto &entry : pg_bindings_)
	{
		if (entry.key.varlevelsup == key.varlevelsup &&
			entry.key.varno == key.varno &&
			entry.key.varattno == key.varattno)
		{
			out_lt = entry.logical_type;
			return out_lt.IsValid();
		}
	}
	if (var->varlevelsup > 0 && parent_)
	{
		Var outer = *var;
		outer.varlevelsup -= 1;
		return parent_->TryLookupRegisteredColumnType(&outer, out_lt);
	}
	return false;
}

size_t
QueryBinder::EstimateBaseCardinality(::RangeTblEntry *rte)
{
	if (rte->rtekind != RTE_RELATION || !OidIsValid(rte->relid))
		return 0;
	Relation rel = relation_open(rte->relid, NoLock);
	if (rel == nullptr)
		return 0;
	BlockNumber pages = 0;
	double reltuples = 0;
	double allvisfrac = 0;
	estimate_rel_size(rel, nullptr, &pages, &reltuples, &allvisfrac);
	relation_close(rel, NoLock);
	if (reltuples <= 0)
		return 0;
	return std::max<size_t>(1, static_cast<size_t>(std::ceil(reltuples)));
}

void
QueryBinder::RegisterOutputBindings(int rtindex, ::RangeTblEntry *rte, yaap::LogicalOperator *plan)
{
	if (!rte || !plan)
		return;
	auto outputs = CollectProducedOutputs(plan);
	if (!outputs.empty())
	{
		for (size_t idx = 0; idx < outputs.size(); ++idx)
			pg_bindings_.push_back(PgBoundColumnEntry{
				PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
				outputs[idx].binding,
				outputs[idx].logical_type});
		return;
	}
	if (rte->eref && rte->eref->colnames)
	{
		yaap::LogicalOperator *producer = SkipTransparentOperators(plan);
		if (producer && producer->type == yaap::LogicalOperatorType::LOGICAL_GET)
		{
			auto *get = static_cast<yaap::LogicalGet *>(producer);
			const size_t column_count = list_length(rte->eref->colnames);
			for (size_t idx = 0; idx < column_count; ++idx)
			{
				const LogicalType lt = idx < get->output_types.size()
					? get->output_types[idx].logical_type
					: LogicalType::Invalid();
				pg_bindings_.push_back(PgBoundColumnEntry{
					PgBindingKey{0, rtindex, static_cast<int>(idx + 1)},
					yaap::ColumnBinding{get->table_index, yaap::ProjectionIndex{idx}},
					lt});
			}
		}
	}
}

void
QueryBinder::PropagateUnaryCardinality(yaap::LogicalOperator &op)
{
	if (op.children.size() == 1 && op.children[0] != nullptr)
		op.estimated_cardinality = op.children[0]->estimated_cardinality;
}

void
QueryBinder::PropagateCrossProductCardinality(yaap::LogicalCrossProduct &op)
{
	if (op.children.size() != 2)
		return;
	const size_t l = op.children[0]->estimated_cardinality;
	const size_t r = op.children[1]->estimated_cardinality;
	op.estimated_cardinality = (l == 0 || r == 0) ? 0 : l * r;
}


std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindFromExprList(::List *fromlist)
{
	if (fromlist == nullptr || list_length(fromlist) == 0)
		return nullptr;

	ListCell *lc;
	std::unique_ptr<yaap::LogicalOperator> left_child;
	foreach(lc, fromlist)
	{
		auto child = BindFromNode(static_cast<::Node *>(lfirst(lc)));
		if (!child)
			return nullptr;
		if (!left_child)
		{
			left_child = std::move(child);
		}
		else
		{
			std::set<size_t> left_tables;
			CollectOutputTables(left_child.get(), left_tables);
			auto corr = CollectCorrelatedColumnsFromPlan(child.get(), left_tables);
			if (!corr.empty())
			{
				auto dep = std::make_unique<yaap::LogicalDependentJoin>(yaap::JOIN_INNER);
				dep->dependent = true;
				dep->perform_delim = true;
				dep->is_lateral_join = true;
				dep->correlated_columns = std::move(corr);
				dep->estimated_cardinality = left_child->estimated_cardinality;
				dep->children.push_back(std::move(left_child));
				dep->children.push_back(std::move(child));
				left_child = std::move(dep);
			}
			else
			{
				auto cp = std::make_unique<yaap::LogicalCrossProduct>();
				cp->children.push_back(std::move(left_child));
				cp->children.push_back(std::move(child));
				PropagateCrossProductCardinality(*cp);
				left_child = std::move(cp);
			}
		}
	}
	return left_child;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindFromNode(::Node *pg_node)
{
	if (!pg_node)
		return nullptr;

	if (IsA(pg_node, RangeTblRef))
	{
		RangeTblRef *rtref = reinterpret_cast<RangeTblRef *>(pg_node);
		RangeTblEntry *rte = GetRte(rtref->rtindex);

		if (rte->rtekind == RTE_RELATION)
		{
			struct RelationCloseGuard {
				Relation rel = nullptr;
				~RelationCloseGuard()
				{
					if (rel != nullptr)
						relation_close(rel, NoLock);
				}
			};
			if (!OidIsValid(rte->relid))
				throw yaap::UnsupportedQueryException("Unsupported relation RTE without valid relid");

			RelationCloseGuard rel_guard{relation_open(rte->relid, NoLock)};
			Relation rel = rel_guard.rel;
			if (rel == nullptr || rel->rd_rel == nullptr)
				throw yaap::UnsupportedQueryException("Failed to open scanned relation");
			if (rel->rd_rel->relkind != RELKIND_RELATION &&
				rel->rd_rel->relkind != RELKIND_MATVIEW &&
				rel->rd_rel->relkind != RELKIND_PARTITIONED_TABLE)
				throw yaap::UnsupportedQueryException("Unsupported relation kind (requires table, partitioned table, or materialized view)");
			if (rel->rd_rel->relkind == RELKIND_MATVIEW && !RelationIsPopulated(rel))
				throw yaap::UnsupportedQueryException("Materialized view has not been populated");
			if (rel->rd_rel->relpersistence == RELPERSISTENCE_TEMP)
				*uses_temp_table_ = true;

			const bool is_partitioned_parent = (rel->rd_rel->relkind == RELKIND_PARTITIONED_TABLE);
			const bool is_inherited_parent = (!is_partitioned_parent && rte->inh && rel->rd_rel->relhassubclass);
			const bool is_multi_rel = is_partitioned_parent || is_inherited_parent;
			if (!is_partitioned_parent && rel->rd_rel->relam != HEAP_TABLE_AM_OID)
				throw yaap::UnsupportedQueryException("Unsupported table access method (requires heap)");
			RecordReferencedRelid(static_cast<uint32_t>(rte->relid));

			std::vector<yaap::PartitionLeafSpec> multi_rel_leaves;
			size_t multi_rel_est_rows = 0;
			if (is_multi_rel)
			{
				std::vector<Oid> leaf_oids;
				if (is_partitioned_parent)
				{
					if (rte->inh)
					{
						std::function<void(Relation)> collect_part_leaves = [&](Relation cur) {
							PartitionDesc partdesc = RelationGetPartitionDesc(cur, /*omit_detached=*/true);
							if (partdesc == nullptr)
								return;
							for (int p = 0; p < partdesc->nparts; ++p)
							{
								const Oid child_oid = partdesc->oids[p];
								RelationCloseGuard child_guard{relation_open(child_oid, AccessShareLock)};
								Relation child_rel = child_guard.rel;
								if (child_rel == nullptr || child_rel->rd_rel == nullptr)
									throw yaap::UnsupportedQueryException("Failed to open child partition relation");
								RecordReferencedRelid(static_cast<uint32_t>(child_oid));
								if (child_rel->rd_rel->relkind == RELKIND_PARTITIONED_TABLE)
									collect_part_leaves(child_rel);
								else if (child_rel->rd_rel->relkind == RELKIND_RELATION)
									leaf_oids.push_back(child_oid);
								else
									throw yaap::UnsupportedQueryException("Unsupported non-table leaf partition relkind");
							}
						};
						collect_part_leaves(rel);
					}
				}
				else
				{
					if (rel->rd_att != nullptr && rel->rd_att->constr != nullptr &&
						rel->rd_att->constr->has_generated_virtual)
						throw yaap::UnsupportedQueryException(
							"Unsupported inherited relation with virtual generated columns");
					struct ListFreeGuard {
						List *l = NIL;
						~ListFreeGuard() { if (l != NIL) list_free(l); }
					} inh_guard{find_all_inheritors(rte->relid, AccessShareLock, NULL)};
					ListCell *ilc;
					foreach(ilc, inh_guard.l)
					{
						const Oid member_oid = lfirst_oid(ilc);
						RecordReferencedRelid(static_cast<uint32_t>(member_oid));
						leaf_oids.push_back(member_oid);
					}
				}

				TupleDesc parent_td = RelationGetDescr(rel);
				multi_rel_leaves.reserve(leaf_oids.size());
				for (Oid leaf_oid : leaf_oids)
				{
					RelationCloseGuard leaf_guard{relation_open(leaf_oid, NoLock)};
					Relation leaf = leaf_guard.rel;
					if (leaf == nullptr || leaf->rd_rel == nullptr)
						throw yaap::UnsupportedQueryException("Failed to open leaf partition/child relation");
					if (leaf->rd_rel->relkind != RELKIND_RELATION)
						throw yaap::UnsupportedQueryException("Unsupported non-table leaf partition/child");
					if (leaf->rd_rel->relam != HEAP_TABLE_AM_OID)
						throw yaap::UnsupportedQueryException("Unsupported non-heap leaf partition/child");
					if (leaf->rd_rel->relrowsecurity)
						throw yaap::UnsupportedQueryException("Unsupported row-level security on leaf partition/child");
					if (leaf->rd_rel->relpersistence == RELPERSISTENCE_TEMP)
						*uses_temp_table_ = true;

					TupleDesc leaf_td = RelationGetDescr(leaf);
					yaap::PartitionLeafSpec spec;
					spec.relid = static_cast<unsigned int>(leaf_oid);
					spec.parent_to_leaf_attno.assign(
						parent_td != nullptr ? static_cast<size_t>(parent_td->natts) : 0, 0);

					if (parent_td != nullptr)
					{
						for (int idx = 0; idx < parent_td->natts; ++idx)
						{
							Form_pg_attribute pattr = TupleDescAttr(parent_td, idx);
							if (pattr->attisdropped || pattr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL)
								continue;
							bool found_attr = false;
							for (int lidx = 0; leaf_td != nullptr && lidx < leaf_td->natts; ++lidx)
							{
								Form_pg_attribute lattr = TupleDescAttr(leaf_td, lidx);
								if (lattr->attisdropped)
									continue;
								if (std::strcmp(NameStr(lattr->attname), NameStr(pattr->attname)) == 0)
								{
									if (lattr->attgenerated == ATTRIBUTE_GENERATED_VIRTUAL ||
										lattr->atttypid != pattr->atttypid ||
										lattr->atttypmod != pattr->atttypmod ||
										lattr->attcollation != pattr->attcollation)
									{
										throw yaap::UnsupportedQueryException(
											"Unsupported partition/child column attribute mismatch");
									}
									spec.parent_to_leaf_attno[idx] = lattr->attnum;
									found_attr = true;
									break;
								}
							}
							if (!found_attr)
								throw yaap::UnsupportedQueryException("Partition/child missing parent attribute");
						}
					}

					BlockNumber leaf_pages = 0;
					double leaf_tuples = 0.0;
					double leaf_allvis = 0.0;
					estimate_rel_size(leaf, nullptr, &leaf_pages, &leaf_tuples, &leaf_allvis);
					const size_t est_rows = leaf_tuples > 0.0
						? static_cast<size_t>(leaf_tuples)
						: static_cast<size_t>(leaf_pages) * 100u;
					spec.estimated_cardinality = est_rows;
					multi_rel_est_rows += est_rows;
					multi_rel_leaves.push_back(std::move(spec));
				}
			}

			yaap::TableIndex table_index = GenerateTableIndex();
			auto get = std::make_unique<yaap::LogicalGet>(
				table_index,
				rtref->rtindex,
				static_cast<unsigned int>(rte->relid),
				GetRteName(rtref->rtindex));

			if (rte->eref && rte->eref->colnames)
			{
				const size_t column_count = list_length(rte->eref->colnames);
				get->output_names.reserve(column_count);
				get->output_types.reserve(column_count);
				TupleDesc tupdesc = RelationGetDescr(rel);
				for (size_t idx = 0; idx < column_count; ++idx)
				{
					Node *cname = static_cast<Node *>(list_nth(rte->eref->colnames, static_cast<int>(idx)));
					get->output_names.push_back(cname ? strVal(cname) : "col" + std::to_string(idx + 1));
					yaap::ColumnTypeInfo type_info{};
					if (tupdesc != nullptr && idx < static_cast<size_t>(tupdesc->natts))
					{
						Form_pg_attribute attr = TupleDescAttr(tupdesc, static_cast<int>(idx));
						if (!attr->attisdropped && attr->attgenerated != ATTRIBUTE_GENERATED_VIRTUAL)
						{
							TypeBindResult res;
							if (TypeBinder::TryBindType(
									static_cast<uint32_t>(attr->atttypid),
									attr->atttypmod,
									static_cast<uint32_t>(attr->attcollation),
									type_registry_,
									res))
								type_info.logical_type = res.logical_type;
						}
					}
					get->output_types.push_back(type_info);
				}
			}
			if (is_multi_rel)
			{
				get->is_partitioned = true;
				get->partitions = std::move(multi_rel_leaves);
				get->estimated_cardinality = get->partitions.empty()
					? 0
					: std::max<size_t>(1, multi_rel_est_rows);
			}
			else
			{
				get->estimated_cardinality = EstimateBaseCardinality(rte);
			}
			if (rte->tablesample != nullptr)
			{
				::TableSampleClause *tsc = rte->tablesample;
				yaap::TableSampleSpec spec{};
				if (tsc->tsmhandler == F_SYSTEM)
					spec.method = yaap::TableSampleMethod::SYSTEM;
				else if (tsc->tsmhandler == F_BERNOULLI)
					spec.method = yaap::TableSampleMethod::BERNOULLI;
				else
					throw yaap::UnsupportedQueryException("Unsupported TABLESAMPLE method");

				if (tsc->args == nullptr || list_length(tsc->args) != 1)
					throw yaap::UnsupportedQueryException("Unsupported TABLESAMPLE argument list");
				::Node *pct_node = eval_const_expressions(nullptr, static_cast<::Node *>(linitial(tsc->args)));
				if (pct_node == nullptr || !IsA(pct_node, Const))
					throw yaap::UnsupportedQueryException("Non-constant TABLESAMPLE percentage");
				auto *pct_const = reinterpret_cast<Const *>(pct_node);
				if (pct_const->constisnull ||
					(pct_const->consttype != FLOAT4OID && pct_const->consttype != FLOAT8OID))
					throw yaap::UnsupportedQueryException("Unsupported or NULL TABLESAMPLE percentage");
				const double percent = (pct_const->consttype == FLOAT4OID)
					? static_cast<double>(DatumGetFloat4(pct_const->constvalue))
					: DatumGetFloat8(pct_const->constvalue);
				if (std::isnan(percent) || percent < 0.0 || percent > 100.0)
					throw yaap::UnsupportedQueryException("TABLESAMPLE percentage out of [0, 100]");
				spec.sample_percent = percent;
				const double dcutoff = std::rint((static_cast<double>(PG_UINT32_MAX) + 1.0) * percent / 100.0);
				spec.sample_cutoff = static_cast<uint64_t>(dcutoff);

				if (tsc->repeatable != nullptr)
				{
					::Node *rep_node = eval_const_expressions(nullptr, reinterpret_cast<::Node *>(tsc->repeatable));
					if (rep_node == nullptr || !IsA(rep_node, Const))
						throw yaap::UnsupportedQueryException("Non-constant TABLESAMPLE REPEATABLE seed");
					auto *rep_const = reinterpret_cast<Const *>(rep_node);
					if (rep_const->constisnull || rep_const->consttype != FLOAT8OID)
						throw yaap::UnsupportedQueryException("Unsupported or NULL TABLESAMPLE REPEATABLE seed");
					spec.has_repeat_seed = true;
					spec.repeat_seed = DatumGetUInt32(DirectFunctionCall1(hashfloat8, rep_const->constvalue));
				}
				get->tablesample = spec;
				if (spec.sample_percent <= 0.0)
					get->estimated_cardinality = 0;
				else
					get->estimated_cardinality = std::max<size_t>(
						1,
						static_cast<size_t>(std::llround(
							static_cast<double>(get->estimated_cardinality) *
							(spec.sample_percent / 100.0))));
			}
			RegisterOutputBindings(rtref->rtindex, rte, get.get());
			return get;
		}

		if (rte->rtekind == RTE_SUBQUERY)
		{
			if (!rte->subquery || !IsA(rte->subquery, Query))
				throw yaap::UnsupportedQueryException("Unsupported subquery RTE");
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			child.cte_scopes_ = cte_scopes_;
			auto subquery = child.BindQuery(reinterpret_cast<::Query *>(rte->subquery));
			if (!subquery)
				throw yaap::UnsupportedQueryException("Failed to bind subquery RTE");
			next_table_index_ = child.next_table_index_;
			RegisterOutputBindings(rtref->rtindex, rte, subquery.get());
			return subquery;
		}

		if (rte->rtekind == RTE_CTE)
		{
			CommonTableExpr *cte = nullptr;
			size_t found_scope_idx = cte_scopes_.size();
			if (!cte_scopes_.empty() && rte->ctelevelsup < cte_scopes_.size())
			{
				const size_t target_idx = cte_scopes_.size() - 1 - rte->ctelevelsup;
				for (auto *entry : cte_scopes_[target_idx])
				{
					if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0)
					{
						cte = entry;
						found_scope_idx = target_idx;
						break;
					}
				}
			}
			if (!cte)
			{
				for (size_t s = cte_scopes_.size(); s-- > 0;)
				{
					for (auto *entry : cte_scopes_[s])
					{
						if (entry && entry->ctename && rte->ctename && strcmp(entry->ctename, rte->ctename) == 0)
						{
							cte = entry;
							found_scope_idx = s;
							break;
						}
					}
					if (cte)
						break;
				}
			}
			if (cte != nullptr)
			{
				for (size_t i = active_recursive_ctes_.size(); i-- > 0;)
				{
					const auto &entry = active_recursive_ctes_[i];
					if (entry.cte == cte && entry.is_self_scope == static_cast<bool>(rte->self_reference))
					{
						const yaap::TableIndex ref_cte_index = rte->self_reference
							? entry.working_cte_index
							: entry.final_cte_index;
						auto cte_ref = std::make_unique<yaap::LogicalCTERef>(
							GenerateTableIndex(), ref_cte_index, entry.cte_name);
						cte_ref->output_names = entry.output_names;
						cte_ref->output_types.reserve(entry.output_types.size());
						for (const auto &lt : entry.output_types)
						{
							ColumnTypeInfo info;
							info.logical_type = lt;
							cte_ref->output_types.push_back(std::move(info));
						}
						cte_ref->estimated_cardinality = EstimateBaseCardinality(rte);
						RegisterOutputBindings(rtref->rtindex, rte, cte_ref.get());
						return cte_ref;
					}
				}
			}
			if (rte->self_reference)
				throw yaap::UnsupportedQueryException("Unsupported recursive CTE");
			if (!cte || !cte->ctequery || !IsA(cte->ctequery, Query))
				throw yaap::UnsupportedQueryException("Unsupported CTE RTE");
			QueryBinder child(type_registry_, this);
			child.next_table_index_ = next_table_index_;
			if (found_scope_idx < cte_scopes_.size())
				child.cte_scopes_.assign(cte_scopes_.begin(), cte_scopes_.begin() + found_scope_idx + 1);
			else
				child.cte_scopes_ = cte_scopes_;
			auto cte_plan = child.BindQuery(reinterpret_cast<::Query *>(cte->ctequery));
			if (!cte_plan)
				throw yaap::UnsupportedQueryException("Failed to bind CTE RTE");
			next_table_index_ = child.next_table_index_;
			RegisterOutputBindings(rtref->rtindex, rte, cte_plan.get());
			return cte_plan;
		}

		if (rte->rtekind == RTE_VALUES)
		{
			if (rte->values_lists == nullptr || list_length(rte->values_lists) == 0)
				throw yaap::UnsupportedQueryException("Unsupported empty VALUES RTE");

			std::function<bool(const yaap::Expression *)> has_col_or_agg =
				[&](const yaap::Expression *e) -> bool {
					if (e == nullptr)
						return false;
					switch (e->type)
					{
						case yaap::ExpressionType::BOUND_COLUMN_REF:
						case yaap::ExpressionType::BOUND_AGGREGATE:
							return true;
						case yaap::ExpressionType::BOUND_FUNCTION:
						{
							const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
							for (const auto &c : fn->children)
								if (has_col_or_agg(c.get())) return true;
							if (fn->filter_expr && has_col_or_agg(fn->filter_expr.get()))
								return true;
							return false;
						}
						case yaap::ExpressionType::BOUND_CONJUNCTION:
							for (const auto &c : static_cast<const yaap::BoundConjunctionExpression *>(e)->children)
								if (has_col_or_agg(c.get())) return true;
							return false;
						case yaap::ExpressionType::BOUND_CASE:
						{
							const auto *cs = static_cast<const yaap::BoundCaseExpression *>(e);
							for (const auto &chk : cs->case_checks)
								if (has_col_or_agg(chk.when_expr.get()) || has_col_or_agg(chk.then_expr.get()))
									return true;
							return has_col_or_agg(cs->else_expr.get());
						}
						case yaap::ExpressionType::BOUND_CAST:
							return has_col_or_agg(static_cast<const yaap::BoundCastExpression *>(e)->child.get());
						default:
							return false;
					}
				};

			const size_t n_cols = static_cast<size_t>(
				list_length(reinterpret_cast<::List *>(linitial(rte->values_lists))));
			if (n_cols == 0)
				throw yaap::UnsupportedQueryException("Unsupported zero-column VALUES RTE");

			std::vector<std::vector<std::unique_ptr<yaap::Expression>>> bound_rows;
			bound_rows.reserve(static_cast<size_t>(list_length(rte->values_lists)));
			ListCell *rlc;
			foreach(rlc, rte->values_lists)
			{
				::List *row_list = reinterpret_cast<::List *>(lfirst(rlc));
				if (row_list == nullptr || static_cast<size_t>(list_length(row_list)) != n_cols)
					throw yaap::UnsupportedQueryException("Inconsistent column count in VALUES RTE");
				std::vector<std::unique_ptr<yaap::Expression>> row_exprs;
				row_exprs.reserve(n_cols);
				ListCell *clc;
				foreach(clc, row_list)
				{
					auto expr = BindExpression(static_cast<::Node *>(lfirst(clc)));
					if (!expr)
						throw yaap::UnsupportedQueryException("Failed to bind VALUES expression");
					if (ExpressionContainsSubquery(expr.get()) || has_col_or_agg(expr.get()))
						throw yaap::UnsupportedQueryException(
							"Unsupported correlated or subquery expression inside VALUES");
					row_exprs.push_back(std::move(expr));
				}
				bound_rows.push_back(std::move(row_exprs));
			}

			auto values = std::make_unique<yaap::LogicalValues>(GenerateTableIndex());
			values->output_names.reserve(n_cols);
			values->output_types.reserve(n_cols);
			for (size_t c = 0; c < n_cols; ++c)
			{
				std::string cname = "column" + std::to_string(c + 1);
				if (rte->eref && rte->eref->colnames &&
					static_cast<int>(c) < list_length(rte->eref->colnames))
				{
					::Node *cn = static_cast<::Node *>(list_nth(rte->eref->colnames, static_cast<int>(c)));
					if (cn != nullptr)
						cname = strVal(cn);
				}
				values->output_names.push_back(std::move(cname));

				const Oid coltype =
					(rte->coltypes && static_cast<int>(c) < list_length(rte->coltypes))
						? list_nth_oid(rte->coltypes, static_cast<int>(c))
						: InvalidOid;
				const int32 coltypmod =
					(rte->coltypmods && static_cast<int>(c) < list_length(rte->coltypmods))
						? list_nth_int(rte->coltypmods, static_cast<int>(c))
						: -1;
				const Oid colcoll =
					(rte->colcollations && static_cast<int>(c) < list_length(rte->colcollations))
						? list_nth_oid(rte->colcollations, static_cast<int>(c))
						: InvalidOid;

				TypeBindResult tres;
				if (!OidIsValid(coltype) ||
					!TypeBinder::TryBindType(static_cast<uint32_t>(coltype), coltypmod,
											 static_cast<uint32_t>(colcoll), type_registry_, tres))
					throw yaap::UnsupportedQueryException("Unsupported VALUES column type");

				LogicalType col_lt = tres.logical_type;
				if (coltype == NUMERICOID && coltypmod < VARHDRSZ)
				{
					int8_t max_scale = 0;
					bool saw_dec = false;
					bool wide = false;
					for (const auto &row_cells : bound_rows)
					{
						const LogicalType &cell_lt = row_cells[c]->return_type;
						if (cell_lt.id == LogicalTypeId::DECIMAL)
						{
							max_scale = saw_dec ? std::max(max_scale, cell_lt.scale) : cell_lt.scale;
							saw_dec = true;
							if (cell_lt.precision > 18 || cell_lt.physical_type == PhysicalType::INT128)
								wide = true;
						}
						else if (cell_lt.id == LogicalTypeId::SMALLINT ||
								 cell_lt.id == LogicalTypeId::INTEGER ||
								 cell_lt.id == LogicalTypeId::BIGINT ||
								 cell_lt.id == LogicalTypeId::DOUBLE ||
								 cell_lt.id == LogicalTypeId::REAL)
						{
							if (!saw_dec)
							{
								max_scale = yaap::core::kDefaultNumericScale;
								saw_dec = true;
							}
						}
					}
					if (saw_dec)
					{
						for (const auto &row_cells : bound_rows)
						{
							const auto *cell = row_cells[c].get();
							if (cell->return_type.id == LogicalTypeId::DECIMAL &&
								cell->return_type.scale < max_scale &&
								cell->return_type.physical_type == PhysicalType::INT64 &&
								cell->type == yaap::ExpressionType::BOUND_CONSTANT)
							{
								const auto *bc = static_cast<const yaap::BoundConstantExpression *>(cell);
								if (!bc->IsNull() && bc->val.HasInt64() &&
									!yaap::core::IsDecimalSpecial(bc->val.GetInt64()))
								{
									yaap::core::NumericWideInt w = yaap::core::DecimalWiden(bc->val.GetInt64());
									for (int s = cell->return_type.scale; s < max_scale; ++s)
									{
										w *= 10;
										if (!yaap::core::DecimalFitsBank64(w))
										{
											wide = true;
											break;
										}
									}
								}
							}
							if (wide)
								break;
						}
						col_lt = LogicalType::Decimal(wide ? 38 : 18, max_scale);
					}
				}

				for (auto &row_cells : bound_rows)
					row_cells[c] = CastOrAdoptType(std::move(row_cells[c]), col_lt, type_registry_);

				yaap::ColumnTypeInfo tinfo{};
				tinfo.logical_type = col_lt;
				values->output_types.push_back(tinfo);
			}

			values->rows = std::move(bound_rows);
			values->estimated_cardinality = values->rows.size();
			RegisterOutputBindings(rtref->rtindex, rte, values.get());
			return values;
		}

		throw yaap::UnsupportedQueryException("Unsupported range table entry kind");
	}

	if (IsA(pg_node, JoinExpr))
	{
		JoinExpr *jexpr = reinterpret_cast<JoinExpr *>(pg_node);
		auto left_child = BindFromNode(jexpr->larg);
		auto right_child = BindFromNode(jexpr->rarg);
		if (!left_child || !right_child)
			throw yaap::UnsupportedQueryException("Failed to bind JoinExpr children");

		const int jt = MapPGJoinType(jexpr->jointype);
		std::set<size_t> left_tables;
		CollectOutputTables(left_child.get(), left_tables);
		auto corr = CollectCorrelatedColumnsFromPlan(right_child.get(), left_tables);
		if (!corr.empty())
		{
			if (jt != yaap::JOIN_INNER && jt != yaap::JOIN_LEFT)
				throw yaap::UnsupportedQueryException("Unsupported LATERAL join type");
			auto join_op = std::make_unique<yaap::LogicalDependentJoin>(jt);
			join_op->dependent = true;
			join_op->perform_delim = true;
			join_op->is_lateral_join = true;
			join_op->correlated_columns = std::move(corr);
			join_op->estimated_cardinality = left_child->estimated_cardinality;
			join_op->children.push_back(std::move(left_child));
			join_op->children.push_back(std::move(right_child));
			if (jexpr->quals != nullptr)
			{
				auto join_cond = BindExpression(jexpr->quals);
				if (!join_cond)
					throw yaap::UnsupportedQueryException("Failed to bind LATERAL JoinExpr quals");
				if (ExpressionContainsSubquery(join_cond.get()))
					throw yaap::UnsupportedQueryException("Unsupported subquery in LATERAL join condition");
				bool is_const_true = false;
				if (join_cond->type == yaap::ExpressionType::BOUND_CONSTANT)
				{
					const auto *c = static_cast<const yaap::BoundConstantExpression *>(join_cond.get());
					is_const_true = !c->IsNull() &&
						c->val.type().id == LogicalTypeId::BOOLEAN &&
						c->val.HasInt64() &&
						c->val.GetInt64() != 0;
				}
				if (!is_const_true)
					join_op->conditions.push_back(std::move(join_cond));
			}
			MarkOuterJoinNullableRtes(jexpr, nullable_rtis_);
			return join_op;
		}

		auto join_op = std::make_unique<yaap::LogicalComparisonJoin>(jt);
		join_op->children.push_back(std::move(left_child));
		join_op->children.push_back(std::move(right_child));
		if (join_op->children[0]->estimated_cardinality != 0 &&
			join_op->children[1]->estimated_cardinality != 0)
			join_op->estimated_cardinality =
				join_op->children[0]->estimated_cardinality * join_op->children[1]->estimated_cardinality;

		if (jexpr->quals != nullptr)
		{
			auto join_cond = BindExpression(jexpr->quals);
			if (!join_cond)
				throw yaap::UnsupportedQueryException("Failed to bind JoinExpr quals");
			join_op->conditions.push_back(std::move(join_cond));
		}
		MarkOuterJoinNullableRtes(jexpr, nullable_rtis_);
		return join_op;
	}

	throw yaap::UnsupportedQueryException(
		std::string("Unsupported FROM node type: ") + std::to_string(nodeTag(pg_node)));
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindSetOperation(::Query *pg_query, ::Node *setop_node)
{
	if (!setop_node)
		throw yaap::UnsupportedQueryException("Set operation missing setOperations tree");
	if (IsA(setop_node, RangeTblRef))
		return BindFromNode(setop_node);
	if (!IsA(setop_node, SetOperationStmt))
		throw yaap::UnsupportedQueryException("Unsupported set operation node type");

	auto *setop_stmt = reinterpret_cast<SetOperationStmt *>(setop_node);
	if (setop_stmt->op != SETOP_UNION &&
		setop_stmt->op != SETOP_INTERSECT &&
		setop_stmt->op != SETOP_EXCEPT)
		throw yaap::UnsupportedQueryException("Unsupported query shape: set operation type");

	auto left = BindSetOperation(pg_query, setop_stmt->larg);
	auto right = BindSetOperation(pg_query, setop_stmt->rarg);
	if (!left || !right)
		throw yaap::UnsupportedQueryException("Failed to bind set operation children");

	auto left_outputs = CollectProducedOutputs(left.get());
	auto right_outputs = CollectProducedOutputs(right.get());
	if (left_outputs.empty() || right_outputs.empty() || left_outputs.size() != right_outputs.size())
		throw yaap::UnsupportedQueryException("Set operation children must expose equal width");

	const size_t col_count = left_outputs.size();
	const bool has_col_types = setop_stmt->colTypes != nullptr &&
		static_cast<size_t>(list_length(setop_stmt->colTypes)) == col_count;
	const bool has_col_typmods = setop_stmt->colTypmods != nullptr &&
		static_cast<size_t>(list_length(setop_stmt->colTypmods)) == col_count;
	const bool has_col_collations = setop_stmt->colCollations != nullptr &&
		static_cast<size_t>(list_length(setop_stmt->colCollations)) == col_count;

	std::vector<LogicalType> common_types;
	common_types.reserve(col_count);
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		LogicalType common = left_outputs[idx].logical_type;
		if (has_col_types)
		{
			const Oid col_oid = list_nth_oid(setop_stmt->colTypes, static_cast<int>(idx));
			const int32 col_typmod = has_col_typmods
				? list_nth_int(setop_stmt->colTypmods, static_cast<int>(idx))
				: -1;
			const Oid col_coll = has_col_collations
				? list_nth_oid(setop_stmt->colCollations, static_cast<int>(idx))
				: InvalidOid;
			common = TypeBinder::BindType(col_oid, col_typmod, col_coll, type_registry_).logical_type;
			if (type_is_collatable(col_oid) && !OidIsValid(col_coll))
			{
				common.capabilities &= static_cast<uint8_t>(
					~(yaap::core::kCapByteHashEq | yaap::core::kCapByteOrderable));
			}
			if (col_oid == NUMERICOID && col_typmod < VARHDRSZ)
			{
				auto branch_dec_digits = [](const LogicalType &t, int &out_int, int8_t &out_scale) -> bool {
					if (t.id == yaap::core::LogicalTypeId::DECIMAL)
					{
						out_scale = t.scale;
						out_int = std::max<int>(0, static_cast<int>(t.precision) - static_cast<int>(t.scale));
						return true;
					}
					if (t.IsIntegral() && t.id != yaap::core::LogicalTypeId::BOOLEAN)
					{
						out_scale = 0;
						out_int = (t.id == yaap::core::LogicalTypeId::BIGINT) ? 19
							: ((t.id == yaap::core::LogicalTypeId::INTEGER || t.id == yaap::core::LogicalTypeId::UINTEGER) ? 10 : 5);
						return true;
					}
					return false;
				};
				int li = 0, ri = 0;
				int8_t ls = 0, rs = 0;
				const bool l_ok = branch_dec_digits(left_outputs[idx].logical_type, li, ls);
				const bool r_ok = branch_dec_digits(right_outputs[idx].logical_type, ri, rs);
				if (l_ok || r_ok)
				{
					const int8_t ms = (l_ok && r_ok) ? std::max(ls, rs) : (l_ok ? ls : rs);
					const int mi = (l_ok && r_ok) ? std::max(li, ri) : (l_ok ? li : ri);
					const bool any_wide =
						(left_outputs[idx].logical_type.id == yaap::core::LogicalTypeId::DECIMAL &&
						 left_outputs[idx].logical_type.precision > 18) ||
						(right_outputs[idx].logical_type.id == yaap::core::LogicalTypeId::DECIMAL &&
						 right_outputs[idx].logical_type.precision > 18);
					const uint8_t out_prec = (ms > 6 || any_wide || mi + static_cast<int>(ms) > 18) ? 38 : 18;
					common = LogicalType::Decimal(out_prec, ms);
				}
			}
		}
		common_types.push_back(common);
	}

	auto remap_pg_bindings = [&](const std::vector<ProducedOutput> &old_outs,
								 const std::vector<ProducedOutput> &new_outs) {
		const size_t n = std::min(old_outs.size(), new_outs.size());
		for (auto &entry : pg_bindings_)
		{
			if (entry.key.varlevelsup != 0)
				continue;
			for (size_t idx = 0; idx < n; ++idx)
			{
				if (SameBinding(entry.binding, old_outs[idx].binding))
				{
					entry.binding = new_outs[idx].binding;
					if (new_outs[idx].logical_type.IsValid())
						entry.logical_type = new_outs[idx].logical_type;
					break;
				}
			}
		}
	};

	auto coerce_branch_outputs = [&](std::unique_ptr<yaap::LogicalOperator> &branch,
									 std::vector<ProducedOutput> &branch_outs) {
		bool needs_proj = false;
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			if (!branch_outs[idx].logical_type.ExactEquals(common_types[idx]))
			{
				needs_proj = true;
				break;
			}
		}
		if (!needs_proj)
			return;
		std::vector<ProducedOutput> old_outs = branch_outs;
		auto proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		proj->output_names.reserve(col_count);
		proj->output_semantic_keys.reserve(col_count);
		proj->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			proj->output_names.push_back(branch_outs[idx].name);
			proj->output_semantic_keys.push_back(branch_outs[idx].semantic_key);
			std::unique_ptr<yaap::Expression> expr;
			if (!branch_outs[idx].logical_type.IsValid() ||
				branch_outs[idx].logical_type.id == yaap::core::LogicalTypeId::UNTYPED_NULL)
			{
				expr = std::make_unique<yaap::BoundConstantExpression>(
					yaap::core::Value::Null(common_types[idx]));
			}
			else
			{
				auto ref = std::make_unique<yaap::BoundColumnRefExpression>(
					branch_outs[idx].binding, "setop_br", branch_outs[idx].name, branch_outs[idx].logical_type);
				expr = branch_outs[idx].logical_type.ExactEquals(common_types[idx])
					? std::unique_ptr<yaap::Expression>(std::move(ref))
					: FunctionBinder::MakeExplicitCast(std::move(ref), common_types[idx], type_registry_);
			}
			proj->expressions.push_back(std::move(expr));
		}
		proj->children.push_back(std::move(branch));
		PropagateUnaryCardinality(*proj);
		branch = std::move(proj);
		branch_outs = CollectProducedOutputs(branch.get());
		remap_pg_bindings(old_outs, branch_outs);
	};

	coerce_branch_outputs(left, left_outputs);
	coerce_branch_outputs(right, right_outputs);

	if (setop_stmt->op == SETOP_INTERSECT || setop_stmt->op == SETOP_EXCEPT)
	{
		if (!setop_stmt->all)
		{
			auto join_op = std::make_unique<yaap::LogicalComparisonJoin>(
				setop_stmt->op == SETOP_INTERSECT ? yaap::JOIN_SEMI : yaap::JOIN_ANTI);
			join_op->null_keys_match = true;
			for (size_t idx = 0; idx < col_count; ++idx)
			{
				const LogicalType &ct = common_types[idx];
				auto lref = std::make_unique<yaap::BoundColumnRefExpression>(
					left_outputs[idx].binding, "setop_l", left_outputs[idx].name, ct);
				auto rref = std::make_unique<yaap::BoundColumnRefExpression>(
					right_outputs[idx].binding, "setop_r", right_outputs[idx].name, ct);
				auto eq = yaap::MakeBoundComparison("=", std::move(lref), std::move(rref));
				if (!eq->bound_fn.IsValid() && ct.SupportsByteHashEq())
				{
					eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
						NativeKernelId::kCmpBytesEqNe,
						"=",
						{ct, ct},
						LogicalType::Boolean(),
						core::KernelBindData::Cmp(CmpKind::EQ));
				}
				if (!eq->bound_fn.IsValid())
					throw yaap::UnsupportedQueryException("Unsupported INTERSECT/EXCEPT column type");
				join_op->conditions.push_back(std::move(eq));
			}
			join_op->children.push_back(std::move(left));
			join_op->children.push_back(std::move(right));
			join_op->estimated_cardinality = join_op->children[0]->estimated_cardinality;

			auto distinct = std::make_unique<yaap::LogicalDistinct>();
			for (size_t idx = 0; idx < col_count; ++idx)
			{
				distinct->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					left_outputs[idx].binding, "setop_l", left_outputs[idx].name, common_types[idx]));
			}
			distinct->children.push_back(std::move(join_op));
			PropagateUnaryCardinality(*distinct);
			remap_pg_bindings(right_outputs, left_outputs);
			return distinct;
		}

		/* INTERSECT ALL / EXCEPT ALL:
		 * Group both branches by all output columns + COUNT(*), join on all keys
		 * (null_keys_match = true), compute exact output multiplicity:
		 *   INTERSECT ALL: CASE WHEN cnt_l <= cnt_r THEN cnt_l ELSE cnt_r END
		 *   EXCEPT ALL   : CASE WHEN cnt_r IS NULL THEN cnt_l
		 *                       WHEN cnt_l > cnt_r THEN cnt_l - cnt_r ELSE 0 END
		 * and replicate each surviving row via LogicalExpandRows. */
		auto make_branch_agg = [&](std::unique_ptr<yaap::LogicalOperator> branch,
								   const std::vector<ProducedOutput> &outs,
								   const char *side_tag) -> std::unique_ptr<yaap::LogicalAggregate> {
			auto agg = std::make_unique<yaap::LogicalAggregate>(GenerateTableIndex(), GenerateTableIndex());
			agg->groups.reserve(col_count);
			agg->group_names.reserve(col_count);
			for (size_t idx = 0; idx < col_count; ++idx)
			{
				agg->groups.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
					outs[idx].binding, side_tag, outs[idx].name, common_types[idx]));
				agg->group_names.push_back(outs[idx].name);
			}
			bool found_cnt = false;
			auto count_star = yaap::core::AggregateRegistry::Instance().Resolve(
				"count", {}, true, LogicalType::Bigint(), &found_cnt);
			if (!found_cnt || !count_star.IsValid())
				throw yaap::UnsupportedQueryException("count(*) aggregate not registered");
			agg->expressions.push_back(std::make_unique<yaap::BoundAggregateExpression>(
				"count", std::move(count_star), false, LogicalType::Bigint()));
			agg->aggregate_names.push_back("__setop_cnt");
			agg->children.push_back(std::move(branch));
			PropagateUnaryCardinality(*agg);
			return agg;
		};

		auto agg_l = make_branch_agg(std::move(left), left_outputs, "setop_l");
		auto agg_r = make_branch_agg(std::move(right), right_outputs, "setop_r");
		const yaap::TableIndex l_grp_tbl = agg_l->group_index;
		const yaap::TableIndex l_agg_tbl = agg_l->aggregate_index;
		const yaap::TableIndex r_grp_tbl = agg_r->group_index;
		const yaap::TableIndex r_agg_tbl = agg_r->aggregate_index;

		auto join_op = std::make_unique<yaap::LogicalComparisonJoin>(
			setop_stmt->op == SETOP_INTERSECT ? yaap::JOIN_INNER : yaap::JOIN_LEFT);
		join_op->null_keys_match = true;
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			const LogicalType &ct = common_types[idx];
			auto lref = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{l_grp_tbl, yaap::ProjectionIndex{idx}},
				"setop_l", left_outputs[idx].name, ct);
			auto rref = std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{r_grp_tbl, yaap::ProjectionIndex{idx}},
				"setop_r", right_outputs[idx].name, ct);
			auto eq = yaap::MakeBoundComparison("=", std::move(lref), std::move(rref));
			if (!eq->bound_fn.IsValid() && ct.SupportsByteHashEq())
			{
				eq->bound_fn = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCmpBytesEqNe,
					"=",
					{ct, ct},
					LogicalType::Boolean(),
					core::KernelBindData::Cmp(CmpKind::EQ));
			}
			if (!eq->bound_fn.IsValid())
				throw yaap::UnsupportedQueryException("Unsupported INTERSECT ALL / EXCEPT ALL column type");
			join_op->conditions.push_back(std::move(eq));
		}
		join_op->children.push_back(std::move(agg_l));
		join_op->children.push_back(std::move(agg_r));
		join_op->estimated_cardinality = join_op->children[0]->estimated_cardinality;

		auto pre_expand_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		pre_expand_proj->expressions.reserve(col_count + 1);
		pre_expand_proj->output_names.reserve(col_count + 1);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			pre_expand_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{l_grp_tbl, yaap::ProjectionIndex{idx}},
				"setop_l", left_outputs[idx].name, common_types[idx]));
			pre_expand_proj->output_names.push_back(left_outputs[idx].name);
		}
		auto make_l_cnt = [&]() {
			return std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{l_agg_tbl, yaap::ProjectionIndex{0}},
				"agg", "__setop_cnt", LogicalType::Bigint());
		};
		auto make_r_cnt = [&]() {
			return std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{r_agg_tbl, yaap::ProjectionIndex{0}},
				"agg", "__setop_cnt", LogicalType::Bigint());
		};
		auto emit_cnt = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Bigint());
		if (setop_stmt->op == SETOP_INTERSECT)
		{
			auto cmp_le = yaap::MakeBoundComparison("<=", make_l_cnt(), make_r_cnt());
			emit_cnt->case_checks.push_back(yaap::CaseCheck{std::move(cmp_le), make_l_cnt()});
			emit_cnt->else_expr = make_r_cnt();
		}
		else
		{
			auto r_is_null = MakeNullCheckExpr(false, make_r_cnt());
			auto l_gt_r = yaap::MakeBoundComparison(">", make_l_cnt(), make_r_cnt());
			auto l_sub_r = yaap::MakeBoundBinaryArith("-", make_l_cnt(), make_r_cnt());
			auto zero_cnt = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Bigint(0));
			emit_cnt->case_checks.push_back(yaap::CaseCheck{std::move(r_is_null), make_l_cnt()});
			emit_cnt->case_checks.push_back(yaap::CaseCheck{std::move(l_gt_r), std::move(l_sub_r)});
			emit_cnt->else_expr = std::move(zero_cnt);
		}
		pre_expand_proj->expressions.push_back(std::move(emit_cnt));
		pre_expand_proj->output_names.push_back("__setop_repeat_cnt");
		pre_expand_proj->children.push_back(std::move(join_op));
		PropagateUnaryCardinality(*pre_expand_proj);

		const yaap::TableIndex pre_expand_tbl = pre_expand_proj->table_index;
		auto expand = std::make_unique<yaap::LogicalExpandRows>();
		expand->repeat_count = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{pre_expand_tbl, yaap::ProjectionIndex{col_count}},
			"proj", "__setop_repeat_cnt", LogicalType::Bigint());
		expand->children.push_back(std::move(pre_expand_proj));
		PropagateUnaryCardinality(*expand);

		auto out_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		out_proj->expressions.reserve(col_count);
		out_proj->output_names.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			out_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{pre_expand_tbl, yaap::ProjectionIndex{idx}},
				"setop_l", left_outputs[idx].name, common_types[idx]));
			out_proj->output_names.push_back(left_outputs[idx].name);
		}
		out_proj->children.push_back(std::move(expand));
		PropagateUnaryCardinality(*out_proj);

		auto out_proj_outs = CollectProducedOutputs(out_proj.get());
		remap_pg_bindings(left_outputs, out_proj_outs);
		remap_pg_bindings(right_outputs, out_proj_outs);
		return out_proj;
	}

	auto setop = std::make_unique<yaap::LogicalSetOperation>(
		GenerateTableIndex(), yaap::SetOperationType::UNION, true);
	setop->output_names.reserve(col_count);
	for (const auto &output : left_outputs)
		setop->output_names.push_back(output.name);
	setop->output_types = common_types;
	setop->children.push_back(std::move(left));
	setop->children.push_back(std::move(right));
	setop->estimated_cardinality =
		setop->children[0]->estimated_cardinality + setop->children[1]->estimated_cardinality;

	auto setop_outs = CollectProducedOutputs(setop.get());
	remap_pg_bindings(left_outputs, setop_outs);
	remap_pg_bindings(right_outputs, setop_outs);

	if (!setop_stmt->all)
	{
		auto distinct = std::make_unique<yaap::LogicalDistinct>();
		for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
		{
			distinct->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
				"setop",
				setop->output_names[idx],
				common_types[idx]));
		}
		distinct->children.push_back(std::move(setop));
		PropagateUnaryCardinality(*distinct);
		return distinct;
	}
	return setop;
}


std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindProjection(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->targetList == nullptr)
		return input;

	auto projection = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
	ListCell *lc;
	foreach(lc, pg_query->targetList)
	{
		TargetEntry *te = static_cast<TargetEntry *>(lfirst(lc));
		if (te->resjunk)
			continue;

		auto proj_expr = BindExpression(reinterpret_cast<::Node *>(te->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		PromoteScalarSubqueryExpression(proj_expr, input, *this);
		projection->expressions.push_back(std::move(proj_expr));
		projection->output_names.push_back(
			te->resname ? te->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
	}

	const auto extra_junk = CollectExtraProjJunkTargetEntries(pg_query);
	for (TargetEntry *tle : extra_junk)
	{
		auto proj_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!proj_expr)
			throw yaap::UnsupportedQueryException("Failed to bind sort-junk projection expression");
		proj_expr = RewriteToProducedBinding(input.get(), std::move(proj_expr));
		PromoteScalarSubqueryExpression(proj_expr, input, *this);
		projection->expressions.push_back(std::move(proj_expr));
		projection->output_names.push_back(
			tle->resname ? tle->resname : DerivedColumnName(projection->expressions.back().get(), projection->output_names.size()));
	}

	projection->children.push_back(std::move(input));
	PropagateUnaryCardinality(*projection);
	return projection;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindDistinct(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->distinctClause == nullptr)
		return input;
	if (pg_query->hasDistinctOn)
	{
		auto inner_outputs = CollectProducedOutputs(input.get());
		if (inner_outputs.empty())
			throw yaap::UnsupportedQueryException("DISTINCT ON requires non-empty input columns");

		auto window = std::make_unique<yaap::LogicalWindow>(GenerateTableIndex());
		window->rank_limit = 1;
		std::set<Index> distinct_refs;
		ListCell *lc = nullptr;
		foreach(lc, pg_query->distinctClause)
		{
			SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
			if (!distinct_refs.insert(sgc->tleSortGroupRef).second)
				continue;
			TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
			if (!tle)
				throw yaap::UnsupportedQueryException("DISTINCT ON reference not found in targetList");

			std::unique_ptr<yaap::Expression> part_expr;
			if (!TryResolveTargetListBinding(pg_query, tle, input.get(), part_expr))
			{
				part_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
				if (!part_expr)
					throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON partition expression");
				PromoteScalarSubqueryExpression(part_expr, input, *this);
				part_expr = RewriteToProducedBinding(input.get(), std::move(part_expr));
			}
			window->partitions.push_back(std::move(part_expr));
		}
		if (window->partitions.empty())
			throw yaap::UnsupportedQueryException("DISTINCT ON has no partition keys");

		if (pg_query->sortClause != nullptr)
		{
			foreach(lc, pg_query->sortClause)
			{
				SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
				if (distinct_refs.count(sgc->tleSortGroupRef) != 0)
					continue;
				TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
				if (!tle)
					throw yaap::UnsupportedQueryException("DISTINCT ON sort reference not found in targetList");
				bool asc = true;
				if (!pg_yaap_compat_is_ordering_op_asc(sgc->sortop, &asc))
					throw yaap::UnsupportedQueryException("Unsupported DISTINCT ON ORDER BY operator");
				yaap::OrderByNode order_node;
				order_node.ascending = asc;
				order_node.nulls_first = sgc->nulls_first;
				if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
				{
					order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
					if (!order_node.expression)
						throw yaap::UnsupportedQueryException("Failed to bind DISTINCT ON order expression");
					PromoteScalarSubqueryExpression(order_node.expression, input, *this);
					order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
				}
				window->orders.push_back(std::move(order_node));
			}
		}

		yaap::WindowExprNode wnode;
		wnode.function_name = "row_number";
		wnode.output_name = "row_number";
		wnode.kind = yaap::WindowFunctionKind::ROW_NUMBER;
		wnode.return_type = LogicalType::Bigint();
		wnode.frame_mode = yaap::WindowFrameMode::RANGE;
		wnode.frame_start = yaap::WindowFrameBound::UNBOUNDED_PRECEDING;
		wnode.frame_end = yaap::WindowFrameBound::CURRENT_ROW;
		window->window_exprs.push_back(std::move(wnode));
		window->function_names.push_back("row_number");
		window->output_names.push_back("row_number");

		window->children.push_back(std::move(input));
		PropagateUnaryCardinality(*window);

		const yaap::TableIndex win_table = window->table_index;
		auto rn_ref = std::make_unique<yaap::BoundColumnRefExpression>(
			yaap::ColumnBinding{win_table, yaap::ProjectionIndex{0}},
			"win", "row_number", LogicalType::Bigint());
		auto one_const = std::make_unique<yaap::BoundConstantExpression>(yaap::core::Value::Bigint(1));
		auto filter_op = std::make_unique<yaap::LogicalFilter>();
		filter_op->expressions.push_back(
			yaap::MakeBoundComparison("=", std::move(rn_ref), std::move(one_const)));
		filter_op->children.push_back(std::move(window));
		PropagateUnaryCardinality(*filter_op);

		auto post_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		post_proj->expressions.reserve(inner_outputs.size());
		post_proj->output_names.reserve(inner_outputs.size());
		post_proj->output_semantic_keys.reserve(inner_outputs.size());
		for (const auto &out_col : inner_outputs)
		{
			post_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				out_col.binding, out_col.table_name, out_col.name, out_col.logical_type));
			post_proj->output_names.push_back(out_col.name);
			post_proj->output_semantic_keys.push_back(out_col.semantic_key);
		}
		post_proj->children.push_back(std::move(filter_op));
		PropagateUnaryCardinality(*post_proj);

		auto post_outputs = CollectProducedOutputs(post_proj.get());
		for (auto &entry : pg_bindings_)
		{
			if (entry.key.varlevelsup != 0)
				continue;
			for (size_t idx = 0; idx < inner_outputs.size() && idx < post_outputs.size(); ++idx)
			{
				if (SameBinding(entry.binding, inner_outputs[idx].binding))
				{
					entry.binding = post_outputs[idx].binding;
					break;
				}
			}
		}
		return post_proj;
	}

	auto distinct = std::make_unique<yaap::LogicalDistinct>();
	ListCell *lc;
	foreach(lc, pg_query->distinctClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Distinct reference not found in targetList");

		auto distinct_expr = BindExpression(reinterpret_cast<::Node *>(tle->expr));
		if (!distinct_expr)
			throw yaap::UnsupportedQueryException("Failed to bind DISTINCT expression");
		PromoteScalarSubqueryExpression(distinct_expr, input, *this);
		distinct_expr = RewriteToProducedBinding(input.get(), std::move(distinct_expr));
		distinct->expressions.push_back(std::move(distinct_expr));
	}

	distinct->children.push_back(std::move(input));
	PropagateUnaryCardinality(*distinct);
	return distinct;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindOrder(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->sortClause == nullptr)
		return input;

	auto order_op = std::make_unique<yaap::LogicalOrder>();
	ListCell *lc;
	foreach(lc, pg_query->sortClause)
	{
		SortGroupClause *sgc = static_cast<SortGroupClause *>(lfirst(lc));
		TargetEntry *tle = get_sortgroupref_tle(sgc->tleSortGroupRef, pg_query->targetList);
		if (!tle)
			throw yaap::UnsupportedQueryException("Sort reference not found in targetList");

		yaap::OrderByNode order_node;
		order_node.nulls_first = sgc->nulls_first;
		bool asc = true;
		if (pg_yaap_compat_is_ordering_op_asc(sgc->sortop, &asc))
			order_node.ascending = asc;
		if (!TryResolveTargetListBinding(pg_query, tle, input.get(), order_node.expression))
		{
			order_node.expression = BindExpression(reinterpret_cast<::Node *>(tle->expr));
			if (!order_node.expression)
				throw yaap::UnsupportedQueryException("Failed to bind order by expression");
			PromoteScalarSubqueryExpression(order_node.expression, input, *this);
			order_node.expression = RewriteToProducedBinding(input.get(), std::move(order_node.expression));
		}
		order_op->orders.push_back(std::move(order_node));
	}

	order_op->children.push_back(std::move(input));
	PropagateUnaryCardinality(*order_op);
	return order_op;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindLimit(::Query *pg_query, std::unique_ptr<yaap::LogicalOperator> input)
{
	if (pg_query->limitCount == nullptr && pg_query->limitOffset == nullptr)
		return input;

	auto limit = std::make_unique<yaap::LogicalLimit>();
	/* LIMITOPTION_WITH_TIES is only accepted by the parser together with an
	 * ORDER BY clause; the final ordered emission extends the window by all
	 * peers of the last row. */
	limit->limit_with_ties = (pg_query->limitOption == LIMIT_OPTION_WITH_TIES);
	if (pg_query->limitCount != nullptr)
	{
		limit->limit_count = BindExpression(pg_query->limitCount);
		if (!limit->limit_count)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT count");
	}
	if (pg_query->limitOffset != nullptr)
	{
		limit->limit_offset = BindExpression(pg_query->limitOffset);
		if (!limit->limit_offset)
			throw yaap::UnsupportedQueryException("Failed to bind LIMIT offset");
	}

	limit->children.push_back(std::move(input));
	PropagateUnaryCardinality(*limit);
	return limit;
}

std::unique_ptr<yaap::LogicalRecursiveCTE>
QueryBinder::BindRecursiveCte(::CommonTableExpr *cte)
{
	if (!cte || !cte->ctequery || !IsA(cte->ctequery, Query))
		throw yaap::UnsupportedQueryException("Unsupported recursive CTE query");
	if (cte->search_clause != nullptr || cte->cycle_clause != nullptr)
		throw yaap::UnsupportedQueryException("Unsupported recursive CTE SEARCH/CYCLE clause");

	::Query *cte_q = reinterpret_cast<::Query *>(cte->ctequery);
	if (cte_q->commandType != CMD_SELECT ||
		cte_q->hasRowSecurity ||
		cte_q->rowMarks != NIL ||
		!cte_q->setOperations ||
		!IsA(cte_q->setOperations, SetOperationStmt) ||
		cte_q->sortClause != nullptr ||
		cte_q->limitCount != nullptr ||
		cte_q->limitOffset != nullptr ||
		cte_q->distinctClause != nullptr ||
		cte_q->hasAggs ||
		cte_q->hasWindowFuncs ||
		cte_q->groupClause != NIL ||
		cte_q->groupingSets != NIL ||
		cte_q->havingQual != nullptr ||
		cte_q->windowClause != NIL ||
		cte_q->cteList != NIL ||
		(cte_q->jointree && cte_q->jointree->quals != nullptr))
	{
		throw yaap::UnsupportedQueryException("Unsupported recursive CTE query shape");
	}

	ValidateRtable(cte_q->rtable);

	SetOperationStmt *sos = reinterpret_cast<SetOperationStmt *>(cte_q->setOperations);
	if (sos->op != SETOP_UNION)
		throw yaap::UnsupportedQueryException("Unsupported recursive CTE set operation (requires UNION / UNION ALL)");

	const std::string cte_name = cte->ctename ? std::string(cte->ctename) : "cte";
	const yaap::TableIndex final_cte_idx = GenerateTableIndex();
	const yaap::TableIndex working_cte_idx = GenerateTableIndex();

	QueryBinder nr_binder = MakeUncorrelatedSubBinder();
	nr_binder.rtable_ = cte_q->rtable;
	nr_binder.rteperminfos_ = cte_q->rteperminfos;
	auto non_rec = nr_binder.BindSetOperation(cte_q, sos->larg);
	next_table_index_ = nr_binder.next_table_index_;
	if (!non_rec)
		throw yaap::UnsupportedQueryException("Failed to bind recursive CTE non-recursive term");

	auto nr_outputs = CollectProducedOutputs(non_rec.get());
	const size_t col_count = nr_outputs.size();
	if (col_count == 0)
		throw yaap::UnsupportedQueryException("Recursive CTE must output at least 1 column");

	std::vector<std::string> output_names;
	output_names.reserve(col_count);
	if (cte->ctecolnames != nullptr &&
		static_cast<size_t>(list_length(cte->ctecolnames)) == col_count)
	{
		ListCell *nlc;
		foreach(nlc, cte->ctecolnames)
			output_names.push_back(strVal(lfirst(nlc)));
	}
	else
	{
		for (size_t i = 0; i < col_count; ++i)
			output_names.push_back(nr_outputs[i].name);
	}

	const ::List *col_types_list = (cte->ctecoltypes != nullptr &&
		static_cast<size_t>(list_length(cte->ctecoltypes)) == col_count)
		? cte->ctecoltypes : sos->colTypes;
	const ::List *col_typmods_list = (cte->ctecoltypmods != nullptr &&
		static_cast<size_t>(list_length(cte->ctecoltypmods)) == col_count)
		? cte->ctecoltypmods : sos->colTypmods;
	const ::List *col_colls_list = (cte->ctecolcollations != nullptr &&
		static_cast<size_t>(list_length(cte->ctecolcollations)) == col_count)
		? cte->ctecolcollations : sos->colCollations;

	if (col_types_list == nullptr || static_cast<size_t>(list_length(col_types_list)) != col_count)
		throw yaap::UnsupportedQueryException("Recursive CTE missing column type metadata");

	std::vector<LogicalType> common_types;
	common_types.reserve(col_count);
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		const Oid col_oid = list_nth_oid(col_types_list, static_cast<int>(idx));
		const int32 col_typmod = (col_typmods_list != nullptr &&
			static_cast<size_t>(list_length(col_typmods_list)) == col_count)
			? list_nth_int(col_typmods_list, static_cast<int>(idx))
			: -1;
		const Oid col_coll = (col_colls_list != nullptr &&
			static_cast<size_t>(list_length(col_colls_list)) == col_count)
			? list_nth_oid(col_colls_list, static_cast<int>(idx))
			: InvalidOid;
		LogicalType common = TypeBinder::BindType(col_oid, col_typmod, col_coll, type_registry_).logical_type;
		if (type_is_collatable(col_oid) && !OidIsValid(col_coll))
		{
			common.capabilities &= static_cast<uint8_t>(
				~(yaap::core::kCapByteHashEq | yaap::core::kCapByteOrderable));
		}
		if (!common.IsValid() || !common.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported recursive CTE column type");
		common_types.push_back(common);
	}

	/* If non-recursive branch uses numeric precision > 18 with unconstrained DECIMAL overall,
	 * widen common_types[idx] BEFORE binding recursive term so working_cte_idx schema matches. */
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		const Oid col_oid = list_nth_oid(col_types_list, static_cast<int>(idx));
		const int32 col_typmod = (col_typmods_list != nullptr &&
			static_cast<size_t>(list_length(col_typmods_list)) == col_count)
			? list_nth_int(col_typmods_list, static_cast<int>(idx))
			: -1;
		if (col_oid == NUMERICOID && col_typmod < VARHDRSZ &&
			common_types[idx].id == yaap::core::LogicalTypeId::DECIMAL &&
			idx < nr_outputs.size())
		{
			const LogicalType &nt = nr_outputs[idx].logical_type;
			if (nt.id == yaap::core::LogicalTypeId::DECIMAL && nt.precision > 18)
				common_types[idx] = LogicalType::Decimal(
					38, std::max<uint8_t>(nt.scale, common_types[idx].scale));
			else if (nt.id == yaap::core::LogicalTypeId::DECIMAL &&
					 nt.scale > common_types[idx].scale)
				common_types[idx] = LogicalType::Decimal(18, nt.scale);
			else if (nt.id == yaap::core::LogicalTypeId::BIGINT)
				common_types[idx] = LogicalType::Decimal(38, common_types[idx].scale);
		}
	}

	auto coerce_outputs = [&](QueryBinder &term_binder,
							  std::unique_ptr<yaap::LogicalOperator> &branch,
							  std::vector<ProducedOutput> &branch_outs) {
		if (branch_outs.size() != col_count)
			throw yaap::UnsupportedQueryException("Recursive CTE branch column count mismatch");
		bool needs_proj = false;
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			if (!branch_outs[idx].logical_type.ExactEquals(common_types[idx]))
			{
				needs_proj = true;
				break;
			}
		}
		if (!needs_proj)
			return;
		auto proj = std::make_unique<yaap::LogicalProjection>(term_binder.GenerateTableIndex());
		proj->output_names = output_names;
		proj->expressions.reserve(col_count);
		for (size_t idx = 0; idx < col_count; ++idx)
		{
			std::unique_ptr<yaap::Expression> expr;
			if (!branch_outs[idx].logical_type.IsValid() ||
				branch_outs[idx].logical_type.id == yaap::core::LogicalTypeId::UNTYPED_NULL)
			{
				expr = std::make_unique<yaap::BoundConstantExpression>(
					yaap::core::Value::Null(common_types[idx]));
			}
			else
			{
				auto ref = std::make_unique<yaap::BoundColumnRefExpression>(
					branch_outs[idx].binding, "rec_br", output_names[idx], branch_outs[idx].logical_type);
				expr = branch_outs[idx].logical_type.ExactEquals(common_types[idx])
					? std::unique_ptr<yaap::Expression>(std::move(ref))
					: FunctionBinder::MakeExplicitCast(std::move(ref), common_types[idx], type_registry_);
			}
			proj->expressions.push_back(std::move(expr));
		}
		proj->children.push_back(std::move(branch));
		term_binder.PropagateUnaryCardinality(*proj);
		branch = std::move(proj);
		branch_outs = CollectProducedOutputs(branch.get());
	};

	QueryBinder rec_binder = MakeUncorrelatedSubBinder();
	rec_binder.rtable_ = cte_q->rtable;
	rec_binder.rteperminfos_ = cte_q->rteperminfos;
	rec_binder.active_recursive_ctes_.push_back(ActiveRecursiveCteEntry{
		cte, final_cte_idx, working_cte_idx, cte_name, output_names, common_types, true});
	auto rec_plan = rec_binder.BindSetOperation(cte_q, sos->rarg);
	next_table_index_ = rec_binder.next_table_index_;
	if (!rec_plan)
		throw yaap::UnsupportedQueryException("Failed to bind recursive CTE recursive term");

	auto rec_outputs = CollectProducedOutputs(rec_plan.get());

	coerce_outputs(nr_binder, non_rec, nr_outputs);
	next_table_index_ = std::max(next_table_index_, nr_binder.next_table_index_);
	coerce_outputs(rec_binder, rec_plan, rec_outputs);
	next_table_index_ = std::max(next_table_index_, rec_binder.next_table_index_);

	if (!sos->all)
	{
		for (const auto &ct : common_types)
		{
			if (!ct.SupportsHashEq())
				throw yaap::UnsupportedQueryException("Unsupported recursive CTE UNION column type");
		}
	}

	auto rec_op = std::make_unique<yaap::LogicalRecursiveCTE>(
		final_cte_idx, working_cte_idx, cte_name, static_cast<bool>(sos->all));
	rec_op->output_names = output_names;
	rec_op->output_types = common_types;
	rec_op->output_bindings.reserve(col_count);
	rec_op->recursive_output_bindings.reserve(col_count);
	for (size_t idx = 0; idx < col_count; ++idx)
	{
		rec_op->output_bindings.push_back(nr_outputs[idx].binding);
		rec_op->recursive_output_bindings.push_back(rec_outputs[idx].binding);
	}
	rec_op->estimated_cardinality = std::max<size_t>(1, non_rec->estimated_cardinality * 4);
	rec_op->children.push_back(std::move(non_rec));
	rec_op->children.push_back(std::move(rec_plan));

	active_recursive_ctes_.push_back(ActiveRecursiveCteEntry{
		cte, final_cte_idx, working_cte_idx, cte_name, output_names, common_types, false});
	return rec_op;
}

std::unique_ptr<yaap::LogicalOperator>
QueryBinder::BindQuery(::Query *pg_query)
{
	if (!pg_query)
		throw yaap::UnsupportedQueryException("Null Query node");
	if (pg_query->commandType != CMD_SELECT)
		throw yaap::UnsupportedQueryException("Only SELECT is supported");
	if (pg_query->hasRowSecurity)
		throw yaap::UnsupportedQueryException("Unsupported query shape: row-level security enabled");
	if (pg_query->rowMarks != NIL)
		throw yaap::UnsupportedQueryException("Unsupported query shape: FOR UPDATE/SHARE row locking");
	if (!pg_query->jointree)
		throw yaap::UnsupportedQueryException("Query missing jointree");

	ValidateRtable(pg_query->rtable);

	rtable_ = pg_query->rtable;
	rteperminfos_ = pg_query->rteperminfos;
	nullable_rtis_.clear();
	std::vector<::CommonTableExpr *> current_cte_scope;
	ListCell *cte_lc;
	foreach(cte_lc, pg_query->cteList)
		current_cte_scope.push_back(static_cast<CommonTableExpr *>(lfirst(cte_lc)));
	cte_scopes_.push_back(std::move(current_cte_scope));

	std::vector<std::unique_ptr<yaap::LogicalRecursiveCTE>> local_recursive_ctes;
	foreach(cte_lc, pg_query->cteList)
	{
		auto *cte = static_cast<CommonTableExpr *>(lfirst(cte_lc));
		if (cte != nullptr && cte->cterecursive)
		{
			if (cte->cterefcount == 0)
				continue;
			local_recursive_ctes.push_back(BindRecursiveCte(cte));
		}
	}

	std::unique_ptr<yaap::LogicalOperator> plan;
	if (pg_query->setOperations != nullptr)
	{
		plan = BindSetOperation(pg_query, pg_query->setOperations);
	}
	else if (pg_query->jointree->fromlist == nullptr ||
			 list_length(pg_query->jointree->fromlist) == 0)
	{
		plan = std::make_unique<yaap::LogicalDummyScan>(GenerateTableIndex());
	}
	else
	{
		plan = BindFromExprList(pg_query->jointree->fromlist);
		if (!plan)
			throw yaap::UnsupportedQueryException("Failed to bind FROM list");
	}

	if (pg_query->jointree->quals != nullptr)
	{
		auto filter_expr = BindExpression(pg_query->jointree->quals);
		if (!filter_expr)
			throw yaap::UnsupportedQueryException("Failed to bind WHERE condition");
		plan = BindFilterWithSubqueries(*this, std::move(plan), std::move(filter_expr));
	}

	plan = BindAggregate(pg_query, std::move(plan));
	plan = BindHaving(pg_query, std::move(plan));
	plan = BindWindow(pg_query, std::move(plan));
	plan = BindProjection(pg_query, std::move(plan));
	plan = BindDistinct(pg_query, std::move(plan));

	yaap::LogicalProjection *inner_proj =
		(plan != nullptr && plan->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
			? static_cast<yaap::LogicalProjection *>(plan.get())
			: nullptr;
	size_t visible_proj_count = 0;
	if (pg_query->targetList != nullptr)
	{
		ListCell *vlc = nullptr;
		foreach(vlc, pg_query->targetList)
		{
			auto *te = reinterpret_cast<TargetEntry *>(lfirst(vlc));
			if (te != nullptr && !te->resjunk)
				++visible_proj_count;
		}
	}
	const bool need_strip_sort_junk =
		inner_proj != nullptr &&
		visible_proj_count > 0 &&
		inner_proj->expressions.size() > visible_proj_count;
	const yaap::TableIndex inner_proj_table =
		inner_proj != nullptr ? inner_proj->table_index : yaap::TableIndex{0};
	std::vector<std::string> visible_names;
	std::vector<LogicalType> visible_types;
	if (need_strip_sort_junk)
	{
		visible_names.assign(
			inner_proj->output_names.begin(),
			inner_proj->output_names.begin() + static_cast<ptrdiff_t>(visible_proj_count));
		for (size_t i = 0; i < visible_proj_count; ++i)
			visible_types.push_back(inner_proj->expressions[i]->return_type);
	}

	plan = BindOrder(pg_query, std::move(plan));
	plan = BindLimit(pg_query, std::move(plan));

	if (need_strip_sort_junk)
	{
		auto outer_proj = std::make_unique<yaap::LogicalProjection>(GenerateTableIndex());
		for (size_t i = 0; i < visible_proj_count; ++i)
		{
			outer_proj->expressions.push_back(std::make_unique<yaap::BoundColumnRefExpression>(
				yaap::ColumnBinding{inner_proj_table, yaap::ProjectionIndex{i}},
				"proj", visible_names[i], visible_types[i]));
			outer_proj->output_names.push_back(visible_names[i]);
		}
		outer_proj->children.push_back(std::move(plan));
		PropagateUnaryCardinality(*outer_proj);
		plan = std::move(outer_proj);
	}

	for (auto it = local_recursive_ctes.rbegin(); it != local_recursive_ctes.rend(); ++it)
	{
		(*it)->children.push_back(std::move(plan));
		(*it)->estimated_cardinality = (*it)->children[2]->estimated_cardinality;
		plan = std::move(*it);
	}

	return plan;
}

}  // namespace yaap::postgres
