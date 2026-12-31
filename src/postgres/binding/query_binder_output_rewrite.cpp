#include "postgres/binding/query_binder_internal.hpp"

namespace yaap::postgres {

using namespace binder_detail;

namespace {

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

const std::vector<std::string> *
FindOutputSemanticKeys(const BinderSharedState *state, size_t table_index)
{
	if (state == nullptr)
		return nullptr;
	auto it = state->output_semantic_keys.find(table_index);
	return it != state->output_semantic_keys.end() ? &it->second : nullptr;
}

const std::vector<std::string> *
FindRawGroupKeys(const BinderSharedState *state, size_t group_index)
{
	if (state == nullptr)
		return nullptr;
	auto it = state->raw_group_keys.find(group_index);
	return it != state->raw_group_keys.end() ? &it->second : nullptr;
}

const std::vector<std::string> *
FindRawAggregateKeys(const BinderSharedState *state, size_t aggregate_index)
{
	if (state == nullptr)
		return nullptr;
	auto it = state->raw_aggregate_keys.find(aggregate_index);
	return it != state->raw_aggregate_keys.end() ? &it->second : nullptr;
}

const std::vector<WindowSemanticKeys> *
FindWindowSemanticKeys(const BinderSharedState *state, size_t table_index)
{
	if (state == nullptr)
		return nullptr;
	auto it = state->window_semantic_keys.find(table_index);
	return it != state->window_semantic_keys.end() ? &it->second : nullptr;
}

std::unique_ptr<yaap::Expression>
TryRewriteToProducedOutput(yaap::LogicalOperator *input,
						   yaap::Expression *expression,
						   const std::string &fingerprint,
						   const BinderSharedState *state)
{
	if (input == nullptr || expression == nullptr)
		return nullptr;

	auto outputs = CollectProducedOutputs(input, state);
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
			return (!output.semantic_key.empty() && output.semantic_key == fingerprint) ||
				   (!output.raw_semantic_key.empty() && output.raw_semantic_key == fingerprint);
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
	bool out_not_null = matched_output->not_null;
	if (expression->type == yaap::ExpressionType::BOUND_COLUMN_REF)
		out_not_null = out_not_null && static_cast<const yaap::BoundColumnRefExpression *>(expression)->not_null;
	result->not_null = out_not_null;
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
CollectProducedOutputs(yaap::LogicalOperator *input,
					   const BinderSharedState *state)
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
			const auto *proj_keys = FindOutputSemanticKeys(state, projection->table_index.index);
			for (size_t idx = 0; idx < projection->expressions.size(); ++idx)
			{
				auto *source = projection->expressions[idx].get();
				std::string name = idx < projection->output_names.size()
					? projection->output_names[idx]
					: "col" + std::to_string(idx + 1);
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{projection->table_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "proj"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source);
				if (proj_keys != nullptr && idx < proj_keys->size() &&
					!(*proj_keys)[idx].empty())
				{
					out.raw_semantic_key = (*proj_keys)[idx];
				}
				outputs.push_back(std::move(out));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
		{
			auto *aggregate = static_cast<yaap::LogicalAggregate *>(input);
			const auto *group_keys = FindRawGroupKeys(state, aggregate->group_index.index);
			const auto *agg_keys = FindRawAggregateKeys(state, aggregate->aggregate_index.index);
			for (size_t idx = 0; idx < aggregate->groups.size(); ++idx)
			{
				auto *source = aggregate->groups[idx].get();
				std::string name = idx < aggregate->group_names.size()
					? aggregate->group_names[idx]
					: "group" + std::to_string(idx + 1);
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{aggregate->group_index, yaap::ProjectionIndex{idx}},
					DerivedTableName(source, "group"),
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source);
				if (group_keys != nullptr && idx < group_keys->size() && !(*group_keys)[idx].empty())
					out.raw_semantic_key = (*group_keys)[idx];
				outputs.push_back(std::move(out));
			}
			for (size_t idx = 0; idx < aggregate->expressions.size(); ++idx)
			{
				auto *source = aggregate->expressions[idx].get();
				std::string name = idx < aggregate->aggregate_names.size()
					? aggregate->aggregate_names[idx]
					: "agg" + std::to_string(idx + 1);
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{aggregate->aggregate_index, yaap::ProjectionIndex{idx}},
					"agg",
					std::move(name),
					source != nullptr ? source->return_type : LogicalType::Invalid(),
					source);
				if (agg_keys != nullptr && idx < agg_keys->size() && !(*agg_keys)[idx].empty())
					out.raw_semantic_key = (*agg_keys)[idx];
				outputs.push_back(std::move(out));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_SET_OPERATION:
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(input);
			const auto *setop_keys = FindOutputSemanticKeys(state, setop->table_index.index);
			std::vector<ProducedOutput> left_outs, right_outs;
			if (!setop->children.empty() && setop->children[0] != nullptr)
				left_outs = CollectProducedOutputs(setop->children[0].get(), state);
			if (setop->children.size() > 1 && setop->children[1] != nullptr)
				right_outs = CollectProducedOutputs(setop->children[1].get(), state);
			for (size_t idx = 0; idx < setop->output_names.size(); ++idx)
			{
				LogicalType lt = (idx < setop->output_types.size() && setop->output_types[idx].IsValid())
					? setop->output_types[idx]
					: ((idx < left_outs.size()) ? left_outs[idx].logical_type : LogicalType::Invalid());
				if ((idx >= setop->output_types.size() || !setop->output_types[idx].IsValid()) && idx < right_outs.size())
				{
					const LogicalType &rlt = right_outs[idx].logical_type;
					if ((lt.id == LogicalTypeId::DECIMAL || lt.id == LogicalTypeId::VARNUMERIC) &&
						(rlt.id == LogicalTypeId::VARNUMERIC || lt.id == LogicalTypeId::VARNUMERIC))
						lt = LogicalType::VarNumeric();
					else if (lt.id == LogicalTypeId::DECIMAL && rlt.id == LogicalTypeId::DECIMAL)
						lt = LogicalType::Decimal((std::max(lt.scale, rlt.scale) > 6 || std::max(lt.precision, rlt.precision) > 18) ? 38 : 18, std::max(lt.scale, rlt.scale));
				}
				auto out = MakeProducedOutput(
					yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}}, "setop", setop->output_names[idx], lt);
				if (setop_keys != nullptr && idx < setop_keys->size() && !(*setop_keys)[idx].empty())
					out.semantic_key = (*setop_keys)[idx];
				outputs.push_back(std::move(out));
			}
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_WINDOW:
		{
			auto *window = static_cast<yaap::LogicalWindow *>(input);
			if (window->children.size() == 1 && window->children[0] != nullptr)
			{
				auto child_outputs = CollectProducedOutputs(window->children[0].get(), state);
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
				return CollectProducedOutputs(input->children[1].get(), state);
			break;
		}
		case yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
		{
			if (input->children.size() == 3)
				return CollectProducedOutputs(input->children[2].get(), state);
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
				const bool child_nullable_by_join = (join != nullptr) &&
					((child_idx == 1 && (join->join_type == yaap::JOIN_LEFT ||
										 join->join_type == yaap::JOIN_FULL ||
										 join->join_type == yaap::JOIN_SINGLE)) ||
					 (child_idx == 0 && (join->join_type == yaap::JOIN_RIGHT ||
										 join->join_type == yaap::JOIN_FULL)));
				auto child_outputs = CollectProducedOutputs(input->children[child_idx].get(), state);
				if (child_nullable_by_join)
				{
					for (auto &co : child_outputs)
						co.not_null = false;
				}
				outputs.insert(outputs.end(),
							   std::make_move_iterator(child_outputs.begin()),
							   std::make_move_iterator(child_outputs.end()));
			}
			if (join != nullptr && join->mark_index.has_value())
			{
				outputs.push_back(MakeProducedOutput(
					yaap::ColumnBinding{*join->mark_index, yaap::ProjectionIndex{0}},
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
	yaap::CollectUniqueSubtreeColumnRefs(op, allowed_tables, bindings);
	return bindings;
}

void
CollectOutputTables(yaap::LogicalOperator *op, std::set<size_t> &table_indexes)
{
	yaap::CollectOutputTables(op, table_indexes);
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
			ss << "const:" << constant->return_type.ToString()
			   << ":" << constant->return_type.collation_tag
			   << ":" << static_cast<unsigned>(constant->return_type.flags)
			   << ":" << (constant->IsNull() ? "NULL" : constant->Text());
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
			ss << (p->IsSublink() ? "sublink_param:" : "param:") << p->param_id;
			break;
		}
		case yaap::ExpressionType::BOUND_FUNCTION:
		{
			auto *function = static_cast<yaap::BoundFunctionExpression *>(expression);
			ss << "fn:" << function->function_name
			   << ":" << function->return_type.ToString()
			   << ":" << function->return_type.collation_tag
			   << ":" << static_cast<unsigned>(function->return_type.flags)
			   << ":w" << function->winref
			   << ":k" << static_cast<uint16_t>(function->bound_fn.native_kernel_id)
			   << ":bd(" << function->bound_fn.bind_data.i64
			   << "," << function->bound_fn.bind_data.i32
			   << "," << static_cast<unsigned>(function->bound_fn.bind_data.sub_op)
			   << "," << static_cast<unsigned>(function->bound_fn.bind_data.flags) << ")";
			if (!function->bound_fn.host_payload.empty())
			{
				static constexpr char kHex[] = "0123456789abcdef";
				ss << ":hp";
				for (uint8_t b : function->bound_fn.host_payload)
				{
					ss << kHex[b >> 4] << kHex[b & 0x0Fu];
				}
			}
			ss << "(";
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
			ss << "cast:" << cast->return_type.ToString()
			   << ":" << cast->return_type.collation_tag
			   << ":" << static_cast<unsigned>(cast->return_type.flags)
			   << "(" << ExpressionSemanticKey(cast->child.get()) << ")";
			break;
		}
		case yaap::ExpressionType::BOUND_BINDER_DEFERRED:
		{
			auto *def = static_cast<BinderDeferredExpression *>(expression);
			ss << "deferred:" << static_cast<unsigned>(def->kind) << ":" << (def->flag ? 1 : 0)
			   << ":" << def->opfuncid << ":" << def->inputcollid << ":" << def->opname << ":" << def->row_cmptype << "(";
			for (size_t i = 0; i < def->children.size(); ++i)
				ss << (i > 0 ? "," : "") << ExpressionSemanticKey(def->children[i].get());
			ss << ")";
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
		case yaap::ExpressionType::BOUND_BINDER_DEFERRED:
			for (const auto &c : static_cast<const BinderDeferredExpression *>(expr)->children)
				if (ExprHasDynamicProducedRef(c.get()))
					return true;
			return false;
		default:
			return false;
	}
}

std::unique_ptr<yaap::Expression>
RewriteToProducedBinding(yaap::LogicalOperator *input,
						 std::unique_ptr<yaap::Expression> expression,
						 const BinderSharedState *state)
{
	if (!input || !expression || !ExprHasDynamicProducedRef(expression.get()))
		return expression;

	yaap::LogicalOperator *eff_input = SkipTransparentOperators(input);
	while (eff_input)
	{
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_WINDOW &&
			eff_input->children.size() == 1 && eff_input->children[0] != nullptr)
		{
			eff_input = SkipTransparentOperators(eff_input->children[0].get());
			continue;
		}
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
			eff_input->children.size() == 2 && eff_input->children[1] != nullptr)
		{
			eff_input = SkipTransparentOperators(eff_input->children[1].get());
			continue;
		}
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE &&
			eff_input->children.size() == 3 && eff_input->children[2] != nullptr)
		{
			eff_input = SkipTransparentOperators(eff_input->children[2].get());
			continue;
		}
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
			eff_input->children.size() == 2 && eff_input->children[0] != nullptr)
		{
			auto *j = static_cast<yaap::LogicalComparisonJoin *>(eff_input);
			if (j->join_type == yaap::JOIN_SINGLE ||
				j->join_type == yaap::JOIN_MARK ||
				j->join_type == yaap::JOIN_SEMI ||
				j->join_type == yaap::JOIN_ANTI)
			{
				eff_input = SkipTransparentOperators(eff_input->children[0].get());
				continue;
			}
		}
		break;
	}

	if (eff_input != nullptr && ExprHasDynamicProducedRef(expression.get()))
	{
		const std::string raw_fp = ExpressionSemanticKey(expression.get());
		if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
		{
			auto *setop = static_cast<yaap::LogicalSetOperation *>(eff_input);
			const auto *setop_keys = FindOutputSemanticKeys(state, setop->table_index.index);
			if (setop_keys != nullptr)
			{
				for (size_t idx = 0; idx < setop_keys->size() && idx < setop->output_names.size(); ++idx)
				{
					if (!(*setop_keys)[idx].empty() && (*setop_keys)[idx] == raw_fp)
					{
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
							"setop", setop->output_names[idx], expression->return_type);
					}
				}
			}
		}
		else if (eff_input->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
		{
			auto *agg = static_cast<yaap::LogicalAggregate *>(eff_input);
			const auto *group_keys = FindRawGroupKeys(state, agg->group_index.index);
			const auto *agg_keys = FindRawAggregateKeys(state, agg->aggregate_index.index);
			for (size_t idx = 0; idx < agg->groups.size(); ++idx)
			{
				if (ExpressionSemanticKey(agg->groups[idx].get()) == raw_fp ||
					(group_keys != nullptr && idx < group_keys->size() && (*group_keys)[idx] == raw_fp))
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
					(agg_keys != nullptr && idx < agg_keys->size() && (*agg_keys)[idx] == raw_fp))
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
			const auto *proj_keys = FindOutputSemanticKeys(state, proj->table_index.index);
			for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
			{
				if (ExpressionSemanticKey(proj->expressions[idx].get()) == raw_fp ||
					(proj_keys != nullptr && idx < proj_keys->size() &&
					 !(*proj_keys)[idx].empty() &&
					 (*proj_keys)[idx] == raw_fp))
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
			c = RewriteToProducedBinding(input, std::move(c), state);
		if (fn->filter_expr)
			fn->filter_expr = RewriteToProducedBinding(input, std::move(fn->filter_expr), state);
	}
	else if (expression->type == yaap::ExpressionType::BOUND_AGGREGATE)
	{
		auto *agg = static_cast<yaap::BoundAggregateExpression *>(expression.get());
		for (auto &c : agg->children)
			c = RewriteToProducedBinding(input, std::move(c), state);
		if (agg->filter_expr)
			agg->filter_expr = RewriteToProducedBinding(input, std::move(agg->filter_expr), state);
		for (auto &ok : agg->order_by)
			ok.expr = RewriteToProducedBinding(input, std::move(ok.expr), state);
		for (auto &da : agg->direct_args)
			da = RewriteToProducedBinding(input, std::move(da), state);
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CONJUNCTION)
	{
		for (auto &c : static_cast<yaap::BoundConjunctionExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c), state);
	}
	else if (expression->type == yaap::ExpressionType::BOUND_SUBQUERY)
	{
		auto *subquery = static_cast<yaap::BoundSubqueryExpression *>(expression.get());
		for (auto &c : subquery->children)
			c = RewriteToProducedBinding(input, std::move(c), state);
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
						{
							const auto *join = static_cast<const yaap::LogicalComparisonJoin *>(op);
							if (join->mark_index.has_value())
								local_tables.insert(join->mark_index->index);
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
						case yaap::ExpressionType::BOUND_BINDER_DEFERRED:
							for (const auto &ch : static_cast<const BinderDeferredExpression *>(e)->children)
								inspect_refs(ch.get(), has_local, has_outer);
							return;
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
					if (auto rewritten = TryRewriteToProducedOutput(input, e.get(), fp, state))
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
					case yaap::ExpressionType::BOUND_BINDER_DEFERRED:
						for (auto &ch : static_cast<BinderDeferredExpression *>(e.get())->children)
							rewrite_subplan_expr(ch);
						break;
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
			chk.when_expr = RewriteToProducedBinding(input, std::move(chk.when_expr), state);
			chk.then_expr = RewriteToProducedBinding(input, std::move(chk.then_expr), state);
		}
		if (c->else_expr)
			c->else_expr = RewriteToProducedBinding(input, std::move(c->else_expr), state);
	}
	else if (expression->type == yaap::ExpressionType::BOUND_CAST)
	{
		auto *cast = static_cast<yaap::BoundCastExpression *>(expression.get());
		cast->child = RewriteToProducedBinding(input, std::move(cast->child), state);
	}
	else if (expression->type == yaap::ExpressionType::BOUND_BINDER_DEFERRED)
	{
		for (auto &c : static_cast<BinderDeferredExpression *>(expression.get())->children)
			c = RewriteToProducedBinding(input, std::move(c), state);
	}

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

	auto match_root_along_spine = [&](auto &&self,
									  yaap::LogicalOperator *start_op,
									  std::unique_ptr<yaap::Expression> expr) -> std::unique_ptr<yaap::Expression> {
		if (!start_op || !expr)
			return expr;
		std::string fingerprint = ExpressionSemanticKey(expr.get());
		yaap::LogicalOperator *cur_op = SkipTransparentOperators(start_op);
		while (cur_op != nullptr)
		{
			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_PROJECTION)
			{
				auto *proj = static_cast<yaap::LogicalProjection *>(cur_op);
				const auto *proj_keys = FindOutputSemanticKeys(state, proj->table_index.index);
				for (size_t idx = 0; idx < proj->expressions.size(); ++idx)
				{
					if (ExpressionSemanticKey(proj->expressions[idx].get()) == fingerprint ||
						(proj_keys != nullptr && idx < proj_keys->size() &&
						 !(*proj_keys)[idx].empty() &&
						 (*proj_keys)[idx] == fingerprint))
					{
						auto *src = proj->expressions[idx].get();
						const LogicalType lt = MergeRewrittenColumnType(
							src ? src->return_type : LogicalType::Invalid(), expr->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{proj->table_index, yaap::ProjectionIndex{idx}},
							DerivedTableName(src, "proj"),
							idx < proj->output_names.size() ? proj->output_names[idx]
								: DerivedColumnName(src, idx),
							lt);
					}
				}
				break;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
			{
				auto *agg = static_cast<yaap::LogicalAggregate *>(cur_op);
				const auto *group_keys = FindRawGroupKeys(state, agg->group_index.index);
				const auto *agg_keys = FindRawAggregateKeys(state, agg->aggregate_index.index);
				for (size_t idx = 0; idx < agg->groups.size(); ++idx)
				{
					if (ExpressionSemanticKey(agg->groups[idx].get()) == fingerprint ||
						(group_keys != nullptr && idx < group_keys->size() && (*group_keys)[idx] == fingerprint))
					{
						auto *src = agg->groups[idx].get();
						auto *src_ref = (src && src->type == yaap::ExpressionType::BOUND_COLUMN_REF)
							? static_cast<yaap::BoundColumnRefExpression *>(src) : nullptr;
						const LogicalType lt = MergeRewrittenColumnType(
							src ? src->return_type : LogicalType::Invalid(), expr->return_type);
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
						(agg_keys != nullptr && idx < agg_keys->size() && (*agg_keys)[idx] == fingerprint))
					{
						auto *src = agg->expressions[idx].get();
						const LogicalType lt = MergeRewrittenColumnType(
							src ? src->return_type : LogicalType::Invalid(), expr->return_type);
						return std::make_unique<yaap::BoundColumnRefExpression>(
							yaap::ColumnBinding{agg->aggregate_index, yaap::ProjectionIndex{idx}},
							"agg",
							idx < agg->aggregate_names.size() ? agg->aggregate_names[idx]
								: DerivedColumnName(src, idx),
							lt);
					}
				}
				break;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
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

				auto *top_window = static_cast<yaap::LogicalWindow *>(cur_op);
				yaap::LogicalOperator *fallback_child =
					(top_window->children.size() == 1 && top_window->children[0] != nullptr)
						? top_window->children[0].get()
						: nullptr;

				if (expr->type == yaap::ExpressionType::BOUND_FUNCTION)
				{
					auto *function = static_cast<yaap::BoundFunctionExpression *>(expr.get());
					yaap::LogicalOperator *cur = cur_op;
					while (cur != nullptr)
					{
						cur = SkipTransparentOperators(cur);
						if (cur == nullptr)
							break;
						if (cur->type == yaap::LogicalOperatorType::LOGICAL_WINDOW)
						{
							auto *window = static_cast<yaap::LogicalWindow *>(cur);
							const auto *win_keys = FindWindowSemanticKeys(state, window->table_index.index);
							for (size_t idx = 0; idx < window->function_names.size(); ++idx)
							{
								const bool winref_ok =
									function->winref != 0 &&
									(window->winref == 0 || function->winref == window->winref);
								if (!winref_ok || window->function_names[idx] != function->function_name)
									continue;
								bool args_match = false;
								if (idx < window->window_exprs.size())
								{
									const auto &wexpr = window->window_exprs[idx];
									const WindowSemanticKeys *wsem =
										(win_keys != nullptr && idx < win_keys->size()) ? &(*win_keys)[idx] : nullptr;
									if (wexpr.args.size() == function->children.size() &&
										(wexpr.filter_expr == nullptr) == (function->filter_expr == nullptr))
									{
										args_match = true;
										for (size_t a = 0; a < wexpr.args.size(); ++a)
										{
											const std::string raw_arg_k =
												(wsem != nullptr && a < wsem->raw_arg_keys.size()) ? wsem->raw_arg_keys[a] : std::string();
											if (!expr_or_key_match(wexpr.args[a].get(), function->children[a].get(), raw_arg_k))
											{
												args_match = false;
												break;
											}
										}
										const std::string raw_filter_k =
											wsem != nullptr ? wsem->raw_filter_key : std::string();
										if (args_match && wexpr.filter_expr != nullptr &&
											!expr_or_key_match(wexpr.filter_expr.get(), function->filter_expr.get(), raw_filter_k))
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
										expr->return_type);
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
						if (cur->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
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
				{
					cur_op = SkipTransparentOperators(fallback_child);
					continue;
				}
				break;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE &&
				cur_op->children.size() == 2 && cur_op->children[1] != nullptr)
			{
				cur_op = SkipTransparentOperators(cur_op->children[1].get());
				continue;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_RECURSIVE_CTE &&
				cur_op->children.size() == 3 && cur_op->children[2] != nullptr)
			{
				cur_op = SkipTransparentOperators(cur_op->children[2].get());
				continue;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_DISTINCT &&
				cur_op->children.size() == 1 && cur_op->children[0] != nullptr)
			{
				cur_op = SkipTransparentOperators(cur_op->children[0].get());
				continue;
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
				cur_op->children.size() == 2 && cur_op->children[0] != nullptr)
			{
				auto *join = static_cast<yaap::LogicalComparisonJoin *>(cur_op);
				if (join->join_type == yaap::JOIN_SINGLE ||
					join->join_type == yaap::JOIN_MARK ||
					join->join_type == yaap::JOIN_SEMI ||
					join->join_type == yaap::JOIN_ANTI)
				{
					if (auto produced = TryRewriteToProducedOutput(cur_op, expr.get(), fingerprint, state))
						return produced;
					cur_op = SkipTransparentOperators(cur_op->children[0].get());
					continue;
				}
			}

			if (cur_op->type == yaap::LogicalOperatorType::LOGICAL_SET_OPERATION)
			{
				auto *setop = static_cast<yaap::LogicalSetOperation *>(cur_op);
				const auto *setop_keys = FindOutputSemanticKeys(state, setop->table_index.index);
				auto left_outputs = CollectProducedOutputs(
					cur_op->children.size() >= 1 ? cur_op->children[0].get() : nullptr, state);
				if (setop_keys != nullptr)
				{
					for (size_t idx = 0; idx < setop_keys->size() && idx < setop->output_names.size(); ++idx)
					{
						if (!(*setop_keys)[idx].empty() && (*setop_keys)[idx] == fingerprint)
						{
							const LogicalType lt = MergeRewrittenColumnType(
								idx < left_outputs.size()
									? left_outputs[idx].logical_type
									: LogicalType::Invalid(),
								expr->return_type);
							return std::make_unique<yaap::BoundColumnRefExpression>(
								yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
								"setop", setop->output_names[idx], lt);
						}
					}
				}
				if (cur_op->children.size() == 2)
				{
					if (is_setop_chain(cur_op->children[0].get()))
					{
						expr = self(self, cur_op->children[0].get(), std::move(expr));
						fingerprint = ExpressionSemanticKey(expr.get());
					}
					if (is_setop_chain(cur_op->children[1].get()))
					{
						expr = self(self, cur_op->children[1].get(), std::move(expr));
						fingerprint = ExpressionSemanticKey(expr.get());
					}
					left_outputs = CollectProducedOutputs(cur_op->children[0].get(), state);
					auto right_outputs = CollectProducedOutputs(cur_op->children[1].get(), state);
					if (expr->type == yaap::ExpressionType::BOUND_COLUMN_REF)
					{
						auto *column = static_cast<yaap::BoundColumnRefExpression *>(expr.get());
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
									expr->return_type);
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
								left_outputs[idx].logical_type, expr->return_type);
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
									left_outputs[idx].logical_type, expr->return_type);
								return std::make_unique<yaap::BoundColumnRefExpression>(
									yaap::ColumnBinding{setop->table_index, yaap::ProjectionIndex{idx}},
									"setop", setop->output_names[idx], lt);
							}
						}
					}
				}
				break;
			}

			break;
		}
		if (cur_op != nullptr)
		{
			if (auto produced = TryRewriteToProducedOutput(cur_op, expr.get(), fingerprint, state))
				return produced;
		}
		return expr;
	};

	return match_root_along_spine(match_root_along_spine, input, std::move(expression));
}


}  // namespace binder_detail

}  // namespace yaap::postgres
