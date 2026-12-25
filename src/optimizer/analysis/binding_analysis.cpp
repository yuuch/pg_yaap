#include "optimizer/analysis/binding_analysis.hpp"

#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/logical_operator.hpp"

namespace yaap {

void
CollectExpressionBindings(const Expression *expression, std::set<BindingKey> &out)
{
	if (!expression)
		return;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *col = static_cast<const BoundColumnRefExpression *>(expression);
			out.insert(ToBindingKey(col->binding));
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expression);
			for (const auto &ch : fn->children)
				CollectExpressionBindings(ch.get(), out);
			CollectExpressionBindings(fn->filter_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expression);
			for (const auto &ch : agg->children)
				CollectExpressionBindings(ch.get(), out);
			CollectExpressionBindings(agg->filter_expr.get(), out);
			for (const auto &ok : agg->order_by)
				CollectExpressionBindings(ok.expr.get(), out);
			for (const auto &da : agg->direct_args)
				CollectExpressionBindings(da.get(), out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expression);
			for (const auto &ch : conj->children)
				CollectExpressionBindings(ch.get(), out);
			return;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subq = static_cast<const BoundSubqueryExpression *>(expression);
			for (const auto &ch : subq->children)
				CollectExpressionBindings(ch.get(), out);
			if (subq->subquery_plan)
				CollectSubtreeBindings(subq->subquery_plan.get(), out);
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			for (const auto &chk : c->case_checks)
			{
				CollectExpressionBindings(chk.when_expr.get(), out);
				CollectExpressionBindings(chk.then_expr.get(), out);
			}
			CollectExpressionBindings(c->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectExpressionBindings(
				static_cast<const BoundCastExpression *>(expression)->child.get(), out);
			return;
		default:
			return;
	}
}

void
CollectExpressionColumnRefs(const Expression *expression, std::vector<ColumnBinding> &out)
{
	if (!expression)
		return;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			out.push_back(static_cast<const BoundColumnRefExpression *>(expression)->binding);
			return;
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expression);
			for (const auto &ch : fn->children)
				CollectExpressionColumnRefs(ch.get(), out);
			CollectExpressionColumnRefs(fn->filter_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *agg = static_cast<const BoundAggregateExpression *>(expression);
			for (const auto &ch : agg->children)
				CollectExpressionColumnRefs(ch.get(), out);
			CollectExpressionColumnRefs(agg->filter_expr.get(), out);
			for (const auto &ok : agg->order_by)
				CollectExpressionColumnRefs(ok.expr.get(), out);
			for (const auto &da : agg->direct_args)
				CollectExpressionColumnRefs(da.get(), out);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expression)->children)
				CollectExpressionColumnRefs(ch.get(), out);
			return;
		case ExpressionType::BOUND_SUBQUERY:
			for (const auto &ch : static_cast<const BoundSubqueryExpression *>(expression)->children)
				CollectExpressionColumnRefs(ch.get(), out);
			return;
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			for (const auto &chk : c->case_checks)
			{
				CollectExpressionColumnRefs(chk.when_expr.get(), out);
				CollectExpressionColumnRefs(chk.then_expr.get(), out);
			}
			CollectExpressionColumnRefs(c->else_expr.get(), out);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectExpressionColumnRefs(
				static_cast<const BoundCastExpression *>(expression)->child.get(), out);
			return;
		default:
			return;
	}
}

void
CollectReferencedTables(const Expression *expression, std::set<size_t> &table_indexes)
{
	if (!expression)
		return;

	switch (expression->type)
	{
		case ExpressionType::BOUND_COLUMN_REF: {
			const auto *column_ref = static_cast<const BoundColumnRefExpression *>(expression);
			table_indexes.insert(column_ref->binding.table_index.index);
			return;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *function = static_cast<const BoundFunctionExpression *>(expression);
			for (const auto &child : function->children)
				CollectReferencedTables(child.get(), table_indexes);
			CollectReferencedTables(function->filter_expr.get(), table_indexes);
			return;
		}
		case ExpressionType::BOUND_AGGREGATE: {
			const auto *aggregate = static_cast<const BoundAggregateExpression *>(expression);
			for (const auto &child : aggregate->children)
				CollectReferencedTables(child.get(), table_indexes);
			CollectReferencedTables(aggregate->filter_expr.get(), table_indexes);
			for (const auto &ok : aggregate->order_by)
				CollectReferencedTables(ok.expr.get(), table_indexes);
			for (const auto &da : aggregate->direct_args)
				CollectReferencedTables(da.get(), table_indexes);
			return;
		}
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conjunction = static_cast<const BoundConjunctionExpression *>(expression);
			for (const auto &child : conjunction->children)
				CollectReferencedTables(child.get(), table_indexes);
			return;
		}
		case ExpressionType::BOUND_SUBQUERY: {
			const auto *subquery = static_cast<const BoundSubqueryExpression *>(expression);
			for (const auto &child : subquery->children)
				CollectReferencedTables(child.get(), table_indexes);
			return;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *c = static_cast<const BoundCaseExpression *>(expression);
			for (const auto &chk : c->case_checks)
			{
				CollectReferencedTables(chk.when_expr.get(), table_indexes);
				CollectReferencedTables(chk.then_expr.get(), table_indexes);
			}
			CollectReferencedTables(c->else_expr.get(), table_indexes);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectReferencedTables(
				static_cast<const BoundCastExpression *>(expression)->child.get(), table_indexes);
			return;
		default:
			return;
	}
}

void
CollectReferencedBindingsOutside(const LogicalOperator *op,
								 const std::set<const LogicalOperator *> &skip_nodes,
								 std::set<BindingKey> &out)
{
	if (!op || skip_nodes.count(op) > 0)
		return;

	auto collect_vec = [&](const std::vector<std::unique_ptr<Expression>> &exprs) {
		for (const auto &expr : exprs)
			CollectExpressionBindings(expr.get(), out);
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_GET:
			collect_vec(static_cast<const LogicalGet *>(op)->filters);
			break;
		case LogicalOperatorType::LOGICAL_VALUES:
			for (const auto &row : static_cast<const LogicalValues *>(op)->rows)
				collect_vec(row);
			break;
		case LogicalOperatorType::LOGICAL_FILTER:
			collect_vec(static_cast<const LogicalFilter *>(op)->expressions);
			break;
		case LogicalOperatorType::LOGICAL_PROJECTION:
			collect_vec(static_cast<const LogicalProjection *>(op)->expressions);
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto *agg = static_cast<const LogicalAggregate *>(op);
			collect_vec(agg->groups);
			collect_vec(agg->expressions);
			break;
		}
		case LogicalOperatorType::LOGICAL_DISTINCT:
			collect_vec(static_cast<const LogicalDistinct *>(op)->expressions);
			break;
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &node : static_cast<const LogicalOrder *>(op)->orders)
				CollectExpressionBindings(node.expression.get(), out);
			break;
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			CollectExpressionBindings(
				static_cast<const LogicalExpandRows *>(op)->repeat_count.get(), out);
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto *win = static_cast<const LogicalWindow *>(op);
			collect_vec(win->partitions);
			for (const auto &node : win->orders)
				CollectExpressionBindings(node.expression.get(), out);
			for (const auto &wexpr : win->window_exprs)
			{
				collect_vec(wexpr.args);
				CollectExpressionBindings(wexpr.filter_expr.get(), out);
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			collect_vec(static_cast<const LogicalComparisonJoin *>(op)->conditions);
			break;
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN: {
			const auto *dep = static_cast<const LogicalDependentJoin *>(op);
			collect_vec(dep->conditions);
			for (const auto &binding : dep->correlated_columns)
				out.insert(ToBindingKey(binding));
			break;
		}
		case LogicalOperatorType::LOGICAL_DELIM_GET: {
			const auto *delim = static_cast<const LogicalDelimGet *>(op);
			for (const auto &binding : delim->correlated_columns)
				out.insert(ToBindingKey(binding));
			for (const auto &binding : delim->outer_bindings)
				out.insert(ToBindingKey(binding));
			break;
		}
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			for (const auto &binding : static_cast<const LogicalMaterializedCTE *>(op)->output_bindings)
				out.insert(ToBindingKey(binding));
			break;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto *rec = static_cast<const LogicalRecursiveCTE *>(op);
			for (const auto &binding : rec->output_bindings)
				out.insert(ToBindingKey(binding));
			for (const auto &binding : rec->recursive_output_bindings)
				out.insert(ToBindingKey(binding));
			break;
		}
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto *lim = static_cast<const LogicalLimit *>(op);
			CollectExpressionBindings(lim->limit_count.get(), out);
			CollectExpressionBindings(lim->limit_offset.get(), out);
			break;
		}
		default:
			break;
	}
	for (const auto &child : op->children)
		CollectReferencedBindingsOutside(child.get(), skip_nodes, out);
}

void
CollectSubtreeBindings(const LogicalOperator *op, std::set<BindingKey> &out)
{
	CollectReferencedBindingsOutside(op, {}, out);
}

bool
SubtreeReferencesAnyTable(const LogicalOperator *op, const std::set<size_t> &tables)
{
	if (!op || tables.empty())
		return false;
	std::set<BindingKey> bindings;
	CollectSubtreeBindings(op, bindings);
	for (const auto &bk : bindings)
	{
		if (tables.count(bk.first) > 0)
			return true;
	}
	return false;
}

bool
SubtreeReferencesBinding(const LogicalOperator *op, const ColumnBinding &target)
{
	if (!op)
		return false;
	std::set<BindingKey> bindings;
	CollectSubtreeBindings(op, bindings);
	return bindings.count(ToBindingKey(target)) > 0;
}

void
CollectUniqueExpressionColumnRefs(const Expression *expression, std::vector<ColumnBinding> &out)
{
	std::vector<ColumnBinding> refs;
	CollectExpressionColumnRefs(expression, refs);
	for (const auto &ref : refs)
	{
		bool exists = false;
		for (const auto &cur : out)
		{
			if (cur.table_index.index == ref.table_index.index &&
				cur.column_index.index == ref.column_index.index)
			{
				exists = true;
				break;
			}
		}
		if (!exists)
			out.push_back(ref);
	}
}

ColumnBindingKey
FindEquivRep(const std::map<ColumnBindingKey, ColumnBindingKey> &parent, ColumnBindingKey key)
{
	ColumnBindingKey cur = key;
	for (int hops = 0; hops < 64; ++hops)
	{
		auto it = parent.find(cur);
		if (it == parent.end() || it->second == cur)
			return cur;
		cur = it->second;
	}
	return cur;
}

bool
UnionEquiv(std::map<ColumnBindingKey, ColumnBindingKey> &parent,
		   ColumnBindingKey a,
		   ColumnBindingKey b)
{
	ColumnBindingKey ra = FindEquivRep(parent, a);
	ColumnBindingKey rb = FindEquivRep(parent, b);
	if (ra == rb)
		return false;
	if (rb < ra)
	{
		parent[ra] = rb;
		parent.emplace(rb, rb);
	}
	else
	{
		parent[rb] = ra;
		parent.emplace(ra, ra);
	}
	return true;
}

bool
IsSubset(const std::set<size_t> &candidate, const std::set<size_t> &container)
{
	for (auto value : candidate)
	{
		if (container.find(value) == container.end())
			return false;
	}
	return true;
}


void
CollectUniqueSubtreeColumnRefs(const LogicalOperator *op,
							   const std::set<size_t> &allowed_tables,
							   std::vector<ColumnBinding> &out)
{
	std::set<BindingKey> seen;
	for (const auto &existing : out)
		seen.insert(ToBindingKey(existing));

	auto append_expr = [&](const Expression *expr) {
		if (!expr)
			return;
		std::vector<ColumnBinding> refs;
		CollectExpressionColumnRefs(expr, refs);
		for (const auto &b : refs)
		{
			if (!allowed_tables.empty() && allowed_tables.count(b.table_index.index) == 0)
				continue;
			if (seen.insert(ToBindingKey(b)).second)
				out.push_back(b);
		}
	};

	auto walk = [&](auto &&self, const LogicalOperator *node) -> void {
		if (!node)
			return;
		auto append_list = [&](const std::vector<std::unique_ptr<Expression>> &list) {
			for (const auto &e : list)
				append_expr(e.get());
		};
		switch (node->type)
		{
			case LogicalOperatorType::LOGICAL_GET:
				append_list(static_cast<const LogicalGet *>(node)->filters);
				break;
			case LogicalOperatorType::LOGICAL_FILTER:
				append_list(static_cast<const LogicalFilter *>(node)->expressions);
				break;
			case LogicalOperatorType::LOGICAL_PROJECTION:
				append_list(static_cast<const LogicalProjection *>(node)->expressions);
				break;
			case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
				const auto *agg = static_cast<const LogicalAggregate *>(node);
				append_list(agg->groups);
				append_list(agg->expressions);
				break;
			}
			case LogicalOperatorType::LOGICAL_DISTINCT:
				append_list(static_cast<const LogicalDistinct *>(node)->expressions);
				break;
			case LogicalOperatorType::LOGICAL_ORDER:
				for (const auto &o : static_cast<const LogicalOrder *>(node)->orders)
					append_expr(o.expression.get());
				break;
			case LogicalOperatorType::LOGICAL_WINDOW: {
				const auto *w = static_cast<const LogicalWindow *>(node);
				append_list(w->partitions);
				for (const auto &o : w->orders)
					append_expr(o.expression.get());
				for (const auto &we : w->window_exprs)
				{
					append_list(we.args);
					append_expr(we.filter_expr.get());
				}
				break;
			}
			case LogicalOperatorType::LOGICAL_LIMIT: {
				const auto *lim = static_cast<const LogicalLimit *>(node);
				append_expr(lim->limit_count.get());
				append_expr(lim->limit_offset.get());
				break;
			}
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				append_expr(static_cast<const LogicalExpandRows *>(node)->repeat_count.get());
				break;
			case LogicalOperatorType::LOGICAL_VALUES:
				for (const auto &row : static_cast<const LogicalValues *>(node)->rows)
					append_list(row);
				break;
			case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
			case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
			case LogicalOperatorType::LOGICAL_DELIM_JOIN:
				append_list(static_cast<const LogicalComparisonJoin *>(node)->conditions);
				break;
			default:
				break;
		}
		for (const auto &ch : node->children)
			self(self, ch.get());
	};
	walk(walk, op);
}


const LogicalOperator *
UnwrapPositionalOutputProducer(const LogicalOperator *op) noexcept
{
	while (op != nullptr)
	{
		switch (op->type)
		{
			case LogicalOperatorType::LOGICAL_FILTER:
			case LogicalOperatorType::LOGICAL_ORDER:
			case LogicalOperatorType::LOGICAL_DISTINCT:
			case LogicalOperatorType::LOGICAL_LIMIT:
			case LogicalOperatorType::LOGICAL_WINDOW:
			case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
				if (op->children.size() == 1 && op->children[0] != nullptr)
				{
					op = op->children[0].get();
					continue;
				}
				return op;
			case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
				if (op->children.size() == 2 && op->children[1] != nullptr)
				{
					op = op->children[1].get();
					continue;
				}
				return op;
			case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
				if (op->children.size() == 3 && op->children[2] != nullptr)
				{
					op = op->children[2].get();
					continue;
				}
				return op;
			default:
				return op;
		}
	}
	return nullptr;
}

void
CollectOperatorAncestorTables(const LogicalOperator &op, std::set<size_t> &ancestor_tables)
{
	auto add_expr_refs = [&](const Expression *e) {
		if (e)
			CollectReferencedTables(e, ancestor_tables);
	};
	switch (op.type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION:
			for (const auto &e : static_cast<const LogicalProjection &>(op).expressions)
				add_expr_refs(e.get());
			break;
		case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
			const auto &agg = static_cast<const LogicalAggregate &>(op);
			for (const auto &e : agg.groups)
				add_expr_refs(e.get());
			for (const auto &e : agg.expressions)
				add_expr_refs(e.get());
			break;
		}
		case LogicalOperatorType::LOGICAL_ORDER:
			for (const auto &o : static_cast<const LogicalOrder &>(op).orders)
				add_expr_refs(o.expression.get());
			break;
		case LogicalOperatorType::LOGICAL_DISTINCT:
			for (const auto &e : static_cast<const LogicalDistinct &>(op).expressions)
				add_expr_refs(e.get());
			break;
		case LogicalOperatorType::LOGICAL_LIMIT: {
			const auto &lim = static_cast<const LogicalLimit &>(op);
			add_expr_refs(lim.limit_count.get());
			add_expr_refs(lim.limit_offset.get());
			break;
		}
		case LogicalOperatorType::LOGICAL_EXPAND_ROWS:
			add_expr_refs(static_cast<const LogicalExpandRows &>(op).repeat_count.get());
			break;
		case LogicalOperatorType::LOGICAL_WINDOW: {
			const auto &win = static_cast<const LogicalWindow &>(op);
			for (const auto &e : win.partitions)
				add_expr_refs(e.get());
			for (const auto &o : win.orders)
				add_expr_refs(o.expression.get());
			for (const auto &we : win.window_exprs)
			{
				for (const auto &a : we.args)
					add_expr_refs(a.get());
				add_expr_refs(we.filter_expr.get());
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
		case LogicalOperatorType::LOGICAL_DEPENDENT_JOIN:
		case LogicalOperatorType::LOGICAL_DELIM_JOIN:
			for (const auto &e : static_cast<const LogicalComparisonJoin &>(op).conditions)
				add_expr_refs(e.get());
			if (op.type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
				op.type == LogicalOperatorType::LOGICAL_DELIM_JOIN)
			{
				for (const auto &cc : static_cast<const LogicalDependentJoin &>(op).correlated_columns)
					ancestor_tables.insert(cc.table_index.index);
			}
			break;
		case LogicalOperatorType::LOGICAL_SET_OPERATION:
			for (const auto &ch : op.children)
			{
				const LogicalOperator *prod = UnwrapPositionalOutputProducer(ch.get());
				if (prod && prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
					prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
				{
					CollectOutputTables(ch.get(), ancestor_tables);
				}
			}
			break;
		case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
			for (const auto &ob : static_cast<const LogicalMaterializedCTE &>(op).output_bindings)
				ancestor_tables.insert(ob.table_index.index);
			break;
		case LogicalOperatorType::LOGICAL_RECURSIVE_CTE: {
			const auto &rcte = static_cast<const LogicalRecursiveCTE &>(op);
			for (const auto &ob : rcte.output_bindings)
				ancestor_tables.insert(ob.table_index.index);
			for (const auto &rob : rcte.recursive_output_bindings)
				ancestor_tables.insert(rob.table_index.index);
			break;
		}
		default:
			break;
	}
}

std::set<size_t>
CollectRootPositionalAncestorTables(const LogicalOperator *root)
{
	std::set<size_t> root_ancestors;
	const LogicalOperator *root_prod = UnwrapPositionalOutputProducer(root);
	if (root_prod &&
		root_prod->type != LogicalOperatorType::LOGICAL_PROJECTION &&
		root_prod->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY)
	{
		CollectOutputTables(root, root_ancestors);
	}
	return root_ancestors;
}

}  // namespace yaap
