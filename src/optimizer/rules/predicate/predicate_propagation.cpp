#include "optimizer/rules/predicate/predicate_propagation.hpp"

#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/analysis/output_schema.hpp"
#include "optimizer/rewrite/binding_remapper.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"

#include <functional>
#include <limits>
#include <utility>

namespace yaap {

namespace {

void
DeriveCrossSideConstantFilters(LogicalOperator *op)
{
	if (!op)
		return;

	auto for_each_conjunct_fn = [](const std::vector<std::unique_ptr<Expression>> &exprs,
								   const std::function<void(const BoundFunctionExpression *)> &cb) {
		std::function<void(const Expression *)> visit = [&](const Expression *e) {
			if (!e)
				return;
			if (e->type == ExpressionType::BOUND_CONJUNCTION)
			{
				const auto *conj = static_cast<const BoundConjunctionExpression *>(e);
				if (conj->conjunction_kind == ConjunctionKind::AND)
				{
					for (const auto &ch : conj->children)
						visit(ch.get());
				}
				return;
			}
			if (e->type == ExpressionType::BOUND_FUNCTION)
				cb(static_cast<const BoundFunctionExpression *>(e));
		};
		for (const auto &e : exprs)
			visit(e.get());
	};

	if ((op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN ||
		 op->type == LogicalOperatorType::LOGICAL_DEPENDENT_JOIN ||
		 op->type == LogicalOperatorType::LOGICAL_DELIM_JOIN) &&
		op->children.size() == 2 && op->children[0] && op->children[1])
	{
		auto *join = static_cast<LogicalComparisonJoin *>(op);
		if (join->null_keys_match)
			return;
		if (join->join_type == JOIN_MARK && join->null_aware_mark)
			return;

		const bool can_derive_right =
			(join->join_type == JOIN_INNER ||
			 join->join_type == JOIN_LEFT ||
			 join->join_type == JOIN_SEMI ||
			 join->join_type == JOIN_ANTI);
		const bool can_derive_left =
			(op->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) &&
			!join->dependent &&
			(join->join_type == JOIN_INNER || join->join_type == JOIN_RIGHT);
		if (!can_derive_right && !can_derive_left)
			return;

		std::set<size_t> left_tables;
		std::set<size_t> right_tables;
		CollectOutputTables(join->children[0].get(), left_tables);
		CollectOutputTables(join->children[1].get(), right_tables);

		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
		CollectKnownOutputConstants(join->children[0].get(), left_const_eqs);
		CollectKnownOutputConstants(join->children[1].get(), right_const_eqs);

		std::vector<std::unique_ptr<Expression>> derived_left;
		std::vector<std::unique_ptr<Expression>> derived_right;
		for_each_conjunct_fn(join->conditions, [&](const BoundFunctionExpression *fn) {
			if (can_derive_right && !left_const_eqs.empty())
			{
				if (auto d = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					AppendUniqueFilter(derived_right, std::move(d));
				}
			}
			if (can_derive_left && !right_const_eqs.empty())
			{
				if (auto d = TryDeriveRightFilterFromLeftConstant(
						fn, right_const_eqs, left_tables, &left_const_eqs))
				{
					AppendUniqueFilter(derived_left, std::move(d));
				}
			}
		});

		if (!derived_left.empty())
			join->children[0] = MakeFilterNode(std::move(join->children[0]), std::move(derived_left));
		if (!derived_right.empty())
			join->children[1] = MakeFilterNode(std::move(join->children[1]), std::move(derived_right));
		return;
	}

	if (op->type == LogicalOperatorType::LOGICAL_FILTER &&
		op->children.size() == 1 && op->children[0] &&
		op->children[0]->type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		op->children[0]->children.size() == 2 &&
		op->children[0]->children[0] && op->children[0]->children[1])
	{
		auto *flt = static_cast<LogicalFilter *>(op);
		auto *cross = static_cast<LogicalCrossProduct *>(op->children[0].get());
		std::set<size_t> left_tables;
		std::set<size_t> right_tables;
		CollectOutputTables(cross->children[0].get(), left_tables);
		CollectOutputTables(cross->children[1].get(), right_tables);

		std::map<BindingKey, const BoundConstantExpression *> left_const_eqs;
		std::map<BindingKey, const BoundConstantExpression *> right_const_eqs;
		CollectKnownOutputConstants(cross->children[0].get(), left_const_eqs);
		CollectKnownOutputConstants(cross->children[1].get(), right_const_eqs);
		if (left_const_eqs.empty() && right_const_eqs.empty())
			return;

		std::vector<std::unique_ptr<Expression>> derived_left;
		std::vector<std::unique_ptr<Expression>> derived_right;
		for_each_conjunct_fn(flt->expressions, [&](const BoundFunctionExpression *fn) {
			if (!left_const_eqs.empty())
			{
				if (auto d = TryDeriveRightFilterFromLeftConstant(
						fn, left_const_eqs, right_tables, &right_const_eqs))
				{
					AppendUniqueFilter(derived_right, std::move(d));
				}
			}
			if (!right_const_eqs.empty())
			{
				if (auto d = TryDeriveRightFilterFromLeftConstant(
						fn, right_const_eqs, left_tables, &left_const_eqs))
				{
					AppendUniqueFilter(derived_left, std::move(d));
				}
			}
		});

		if (!derived_left.empty())
			cross->children[0] = MakeFilterNode(std::move(cross->children[0]), std::move(derived_left));
		if (!derived_right.empty())
			cross->children[1] = MakeFilterNode(std::move(cross->children[1]), std::move(derived_right));
	}
}

bool
CanPropagateNativeEquality(const BoundFunctionExpression *fn)
{
	if (!fn || fn->function_name != "=" || fn->children.size() != 2 ||
		!fn->children[0] || !fn->children[1])
	{
		return false;
	}
	const auto &t0 = fn->children[0]->return_type;
	const auto &t1 = fn->children[1]->return_type;
	const bool is_cross_width_int_eq =
		t0.IsIntegral() && t1.IsIntegral() &&
		t0.id != core::LogicalTypeId::BOOLEAN &&
		t1.id != core::LogicalTypeId::BOOLEAN;
	if (fn->bound_fn.IsValid() &&
		fn->bound_fn.provider != core::FunctionProviderKind::NATIVE &&
		!is_cross_width_int_eq)
	{
		return false;
	}
	if (fn->children[0]->return_type.TrimsTrailingSpaces() !=
		fn->children[1]->return_type.TrimsTrailingSpaces())
	{
		return false;
	}
	for (const auto &ch : fn->children)
	{
		const auto &t = ch->return_type;
		if (t.IsStringLike() && !t.SupportsByteHashEq())
			return false;
	}
	return true;
}

template <typename Callback>
void
VisitSafePredicateChildren(LogicalOperator *op, Callback &&cb)
{
	if (!op)
		return;
	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_PROJECTION:
		case LogicalOperatorType::LOGICAL_FILTER:
		case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
			for (auto &child : op->children)
			{
				if (child)
					cb(child);
			}
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			switch (join->join_type)
			{
				case JOIN_INNER:
					for (auto &child : op->children)
					{
						if (child)
							cb(child);
					}
					break;
				case JOIN_LEFT:
				case JOIN_SEMI:
				case JOIN_ANTI:
				case JOIN_SINGLE:
				case JOIN_MARK:
					if (!op->children.empty() && op->children[0])
						cb(op->children[0]);
					break;
				case JOIN_RIGHT:
					if (op->children.size() >= 2 && op->children[1])
						cb(op->children[1]);
					break;
				default:
					break;
			}
			break;
		}
		default:
			break;
	}
}

void
CollectDisjuncts(Expression *expression, std::vector<Expression *> &disjuncts)
{
	if (!expression)
		return;
	if (expression->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *conjunction = static_cast<BoundConjunctionExpression *>(expression);
		if (conjunction->conjunction_kind == ConjunctionKind::OR)
		{
			for (auto &child : conjunction->children)
				CollectDisjuncts(child.get(), disjuncts);
			return;
		}
	}
	disjuncts.push_back(expression);
}

bool
IsValidLikeConstantPattern(const Expression *pattern_expr)
{
	if (!pattern_expr || pattern_expr->type != ExpressionType::BOUND_CONSTANT)
		return false;
	const auto *constant = static_cast<const BoundConstantExpression *>(pattern_expr);
	if (constant->IsNull())
		return true;
	const std::string &pat =
		constant->val.HasRawBytes() ? constant->val.GetRawBytes() : constant->Text();
	size_t trailing_backslashes = 0;
	for (size_t i = pat.size(); i > 0 && pat[i - 1] == '\\'; --i)
		++trailing_backslashes;
	return (trailing_backslashes % 2) == 0;
}

bool
IsStandardComparisonOpName(const std::string &name)
{
	return name == "=" || name == "==" || name == "<>" || name == "!=" ||
		   name == "<" || name == "<=" || name == ">" || name == ">=";
}

bool
IsLikeFamilyFunction(const BoundFunctionExpression &fn)
{
	if (fn.function_name == "~~" || fn.function_name == "!~~" ||
		fn.function_name == "~~*" || fn.function_name == "!~~*" ||
		fn.function_name == "like" || fn.function_name == "not_like" ||
		fn.function_name == "ilike" || fn.function_name == "not_ilike")
	{
		return true;
	}
	if (fn.bound_fn.IsValid() && fn.bound_fn.IsNative())
	{
		switch (fn.bound_fn.native_kernel_id)
		{
			case core::NativeKernelId::kStrLike:
			case core::NativeKernelId::kStrILike:
			case core::NativeKernelId::kStrNotLike:
			case core::NativeKernelId::kStrNotILike:
				return true;
			default:
				break;
		}
	}
	return false;
}

bool
IsExceptionFreeEnvelopeExpr(const Expression *expr)
{
	if (!expr)
		return false;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
		case ExpressionType::BOUND_CONSTANT:
		case ExpressionType::BOUND_PARAM:
		case ExpressionType::BOUND_SQL_VALUE:
			return true;
		case ExpressionType::BOUND_CONJUNCTION: {
			const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
			if (conj->children.empty())
				return false;
			for (const auto &ch : conj->children)
			{
				if (!IsExceptionFreeEnvelopeExpr(ch.get()))
					return false;
			}
			return true;
		}
		case ExpressionType::BOUND_CASE: {
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				if (!IsExceptionFreeEnvelopeExpr(chk.when_expr.get()) ||
					!IsExceptionFreeEnvelopeExpr(chk.then_expr.get()))
				{
					return false;
				}
			}
			return !cs->else_expr || IsExceptionFreeEnvelopeExpr(cs->else_expr.get());
		}
		case ExpressionType::BOUND_CAST: {
			const auto *cast = static_cast<const BoundCastExpression *>(expr);
			if (!IsExceptionFreeEnvelopeExpr(cast->child.get()))
				return false;
			if (cast->try_cast)
				return true;
			if (!cast->bound_fn.IsValid())
				return false;
			return cast->bound_fn.IsNative() &&
				   cast->bound_fn.properties.deterministic &&
				   cast->bound_fn.properties.placement == core::ExecutionPlacement::ANY_WORKER &&
				   !cast->bound_fn.properties.can_throw_on_active_row;
		}
		case ExpressionType::BOUND_FUNCTION: {
			const auto *fn = static_cast<const BoundFunctionExpression *>(expr);
			if (fn->winref != 0 || fn->filter_expr != nullptr)
				return false;
			for (const auto &ch : fn->children)
			{
				if (!IsExceptionFreeEnvelopeExpr(ch.get()))
					return false;
			}
			if (IsLikeFamilyFunction(*fn))
			{
				if (fn->children.size() != 2 || !IsValidLikeConstantPattern(fn->children[1].get()))
					return false;
				if (fn->bound_fn.IsValid())
				{
					return fn->bound_fn.properties.deterministic &&
						   fn->bound_fn.properties.placement ==
							   core::ExecutionPlacement::ANY_WORKER;
				}
				return true;
			}
			if (fn->bound_fn.IsValid())
			{
				if (!fn->bound_fn.properties.deterministic ||
					fn->bound_fn.properties.placement != core::ExecutionPlacement::ANY_WORKER)
				{
					return false;
				}
				if (fn->bound_fn.IsNative())
					return !fn->bound_fn.properties.can_throw_on_active_row;
				return fn->children.size() == 2 && IsStandardComparisonOpName(fn->function_name);
			}
			return (fn->children.size() == 2 && IsStandardComparisonOpName(fn->function_name)) ||
				   (fn->children.size() == 1 &&
					(fn->function_name == "is_null" || fn->function_name == "is_not_null"));
		}
		default:
			return false;
	}
}

void
CollectReferencedColumnsForEnvelope(const Expression *expr, std::set<ColumnBindingKey> &out_cols)
{
	if (!expr)
		return;
	switch (expr->type)
	{
		case ExpressionType::BOUND_COLUMN_REF:
			out_cols.insert(
				MakeColumnBindingKey(static_cast<const BoundColumnRefExpression *>(expr)->binding));
			return;
		case ExpressionType::BOUND_FUNCTION:
			for (const auto &ch : static_cast<const BoundFunctionExpression *>(expr)->children)
				CollectReferencedColumnsForEnvelope(ch.get(), out_cols);
			return;
		case ExpressionType::BOUND_CONJUNCTION:
			for (const auto &ch : static_cast<const BoundConjunctionExpression *>(expr)->children)
				CollectReferencedColumnsForEnvelope(ch.get(), out_cols);
			return;
		case ExpressionType::BOUND_CASE: {
			const auto *cs = static_cast<const BoundCaseExpression *>(expr);
			for (const auto &chk : cs->case_checks)
			{
				CollectReferencedColumnsForEnvelope(chk.when_expr.get(), out_cols);
				CollectReferencedColumnsForEnvelope(chk.then_expr.get(), out_cols);
			}
			CollectReferencedColumnsForEnvelope(cs->else_expr.get(), out_cols);
			return;
		}
		case ExpressionType::BOUND_CAST:
			CollectReferencedColumnsForEnvelope(
				static_cast<const BoundCastExpression *>(expr)->child.get(), out_cols);
			return;
		default:
			return;
	}
}

std::unique_ptr<Expression>
BuildDeduplicatedEnvelopeDisjunction(const std::vector<std::vector<Expression *>> &branch_lists)
{
	std::vector<std::unique_ptr<Expression>> unique_disjuncts;
	std::vector<uint64_t> unique_hashes;

	auto append_unique_disjunct = [&](std::unique_ptr<Expression> cand) {
		if (!cand)
			return;
		const uint64_t h = cand->Hash();
		for (size_t i = 0; i < unique_disjuncts.size(); ++i)
		{
			if (unique_hashes[i] == h && unique_disjuncts[i]->Equals(*cand))
				return;
		}
		unique_hashes.push_back(h);
		unique_disjuncts.push_back(std::move(cand));
	};

	for (const auto &list : branch_lists)
	{
		if (list.empty())
			return nullptr;
		if (list.size() == 1)
		{
			std::vector<Expression *> flat_or;
			CollectDisjuncts(list[0], flat_or);
			for (Expression *d : flat_or)
			{
				if (d != nullptr)
					append_unique_disjunct(d->Copy());
			}
		}
		else
		{
			auto branch_and =
				std::make_unique<BoundConjunctionExpression>(ConjunctionKind::AND);
			branch_and->return_type = core::LogicalType::Boolean();
			branch_and->children.reserve(list.size());
			for (Expression *c : list)
			{
				if (c != nullptr)
					branch_and->children.push_back(c->Copy());
			}
			append_unique_disjunct(std::move(branch_and));
		}
	}

	if (unique_disjuncts.empty())
		return nullptr;
	if (unique_disjuncts.size() == 1)
		return std::move(unique_disjuncts[0]);
	auto derived = std::make_unique<BoundConjunctionExpression>(ConjunctionKind::OR);
	derived->return_type = core::LogicalType::Boolean();
	derived->children = std::move(unique_disjuncts);
	return derived;
}

}  // namespace

OptimizerPass
PredicatePropagation::Pass() const
{
	return OptimizerPass::PREDICATE_PROPAGATION;
}

void
PredicatePropagation::CollectConjuncts(Expression *expression,
									   std::vector<Expression *> &conjuncts) const
{
	if (!expression)
		return;
	if (expression->type == ExpressionType::BOUND_CONJUNCTION)
	{
		auto *conjunction = static_cast<BoundConjunctionExpression *>(expression);
		if (conjunction->conjunction_kind == ConjunctionKind::AND)
		{
			for (auto &child : conjunction->children)
				CollectConjuncts(child.get(), conjuncts);
			return;
		}
	}
	conjuncts.push_back(expression);
}

bool
PredicatePropagation::IsEqualityPredicate(Expression *expression) const
{
	if (!expression || expression->type != ExpressionType::BOUND_FUNCTION)
		return false;
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	return function->function_name == "=" && function->children.size() == 2;
}

bool
PredicatePropagation::IsColumnConstantEquality(Expression *expression,
											   ColumnBinding &binding,
											   BoundConstantExpression *&constant) const
{
	if (!IsEqualityPredicate(expression))
		return false;
	auto unwrap_int_widening_const = [](Expression *expr) -> BoundConstantExpression * {
		while (expr)
		{
			if (expr->type == ExpressionType::BOUND_CONSTANT)
				return static_cast<BoundConstantExpression *>(expr);
			if (expr->type == ExpressionType::BOUND_CAST)
			{
				auto *cast = static_cast<BoundCastExpression *>(expr);
				if (cast->child &&
					cast->child->return_type.IsIntegral() &&
					cast->return_type.IsIntegral() &&
					cast->child->return_type.id != core::LogicalTypeId::BOOLEAN &&
					cast->return_type.id != core::LogicalTypeId::BOOLEAN)
				{
					const auto src_id = cast->child->return_type.id;
					const auto dst_id = cast->return_type.id;
					const bool widening =
						(dst_id == core::LogicalTypeId::BIGINT) ||
						(dst_id == core::LogicalTypeId::INTEGER &&
						 (src_id == core::LogicalTypeId::TINYINT ||
						  src_id == core::LogicalTypeId::SMALLINT ||
						  src_id == core::LogicalTypeId::INTEGER)) ||
						(dst_id == core::LogicalTypeId::SMALLINT &&
						 (src_id == core::LogicalTypeId::TINYINT ||
						  src_id == core::LogicalTypeId::SMALLINT));
					if (widening)
					{
						expr = cast->child.get();
						continue;
					}
				}
			}
			return nullptr;
		}
		return nullptr;
	};
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	auto *left = function->children[0].get();
	auto *right = function->children[1].get();
	if (left->type == ExpressionType::BOUND_COLUMN_REF)
	{
		if (auto *c = unwrap_int_widening_const(right))
		{
			binding = static_cast<BoundColumnRefExpression *>(left)->binding;
			constant = c;
			return true;
		}
	}
	if (right->type == ExpressionType::BOUND_COLUMN_REF)
	{
		if (auto *c = unwrap_int_widening_const(left))
		{
			binding = static_cast<BoundColumnRefExpression *>(right)->binding;
			constant = c;
			return true;
		}
	}
	return false;
}

bool
PredicatePropagation::IsColumnColumnEquality(Expression *expression,
											 ColumnBinding &left,
											 ColumnBinding &right) const
{
	if (!IsEqualityPredicate(expression))
		return false;
	auto *function = static_cast<BoundFunctionExpression *>(expression);
	if (function->children[0]->type != ExpressionType::BOUND_COLUMN_REF ||
		function->children[1]->type != ExpressionType::BOUND_COLUMN_REF)
	{
		return false;
	}
	left = static_cast<BoundColumnRefExpression *>(function->children[0].get())->binding;
	right = static_cast<BoundColumnRefExpression *>(function->children[1].get())->binding;
	return true;
}

void
PredicatePropagation::CollectEqualities(LogicalOperator *op, std::vector<Expression *> &equalities)
{
	if (!op)
		return;

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER: {
			auto *filter = static_cast<LogicalFilter *>(op);
			for (auto &expression : filter->expressions)
			{
				std::vector<Expression *> conjuncts;
				CollectConjuncts(expression.get(), conjuncts);
				for (auto *conjunct : conjuncts)
				{
					if (IsEqualityPredicate(conjunct))
						equalities.push_back(conjunct);
				}
			}
			break;
		}
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			if (join->join_type == JOIN_INNER && !join->null_keys_match)
			{
				for (auto &expression : join->conditions)
				{
					std::vector<Expression *> conjuncts;
					CollectConjuncts(expression.get(), conjuncts);
					for (auto *conjunct : conjuncts)
					{
						if (IsEqualityPredicate(conjunct))
							equalities.push_back(conjunct);
					}
				}
			}
			break;
		}
		default:
			break;
	}

	VisitSafePredicateChildren(op, [&](std::unique_ptr<LogicalOperator> &child) {
		CollectEqualities(child.get(), equalities);
	});
}

std::map<ColumnBindingKey, PredicatePropagation::EqualityClass>
PredicatePropagation::BuildEqualityClasses(const std::vector<Expression *> &equalities) const
{
	std::map<ColumnBindingKey, ColumnBindingKey> parent;
	std::map<ColumnBindingKey, std::pair<std::string, std::string>> labels;
	std::map<ColumnBindingKey, core::LogicalType> column_types;

	auto ensure = [&](ColumnBindingKey key) {
		if (parent.find(key) == parent.end())
			parent[key] = key;
	};

	auto find_root = [&](auto &&self, ColumnBindingKey key) -> ColumnBindingKey {
		auto it = parent.find(key);
		if (it == parent.end())
			return key;
		if (it->second == key)
			return key;
		it->second = self(self, it->second);
		return it->second;
	};

	auto unite = [&](ColumnBindingKey left, ColumnBindingKey right) {
		ensure(left);
		ensure(right);
		auto left_root = find_root(find_root, left);
		auto right_root = find_root(find_root, right);
		if (left_root == right_root)
			return;
		parent[right_root] = left_root;
	};

	for (auto *expression : equalities)
	{
		if (!IsEqualityPredicate(expression) ||
			!CanPropagateNativeEquality(static_cast<BoundFunctionExpression *>(expression)))
		{
			continue;
		}
		ColumnBinding left{};
		ColumnBinding right{};
		BoundConstantExpression *constant = nullptr;
		if (IsColumnColumnEquality(expression, left, right))
		{
			auto *left_ref = static_cast<BoundColumnRefExpression *>(
				static_cast<BoundFunctionExpression *>(expression)->children[0].get());
			auto *right_ref = static_cast<BoundColumnRefExpression *>(
				static_cast<BoundFunctionExpression *>(expression)->children[1].get());
			auto left_key = MakeColumnBindingKey(left);
			auto right_key = MakeColumnBindingKey(right);
			ensure(left_key);
			ensure(right_key);
			labels[left_key] = {left_ref->table_name, left_ref->column_name};
			labels[right_key] = {right_ref->table_name, right_ref->column_name};
			if (left_ref->return_type.IsValid())
				column_types[left_key] = left_ref->return_type;
			if (right_ref->return_type.IsValid())
				column_types[right_key] = right_ref->return_type;
			unite(left_key, right_key);
			continue;
		}

		if (IsColumnConstantEquality(expression, left, constant))
		{
			auto *function = static_cast<BoundFunctionExpression *>(expression);
			auto *column_ref = static_cast<BoundColumnRefExpression *>(
				function->children[0]->type == ExpressionType::BOUND_COLUMN_REF
					? function->children[0].get()
					: function->children[1].get());
			auto key = MakeColumnBindingKey(left);
			ensure(key);
			labels[key] = {column_ref->table_name, column_ref->column_name};
			if (column_ref->return_type.IsValid())
				column_types[key] = column_ref->return_type;
		}
	}

	std::map<ColumnBindingKey, EqualityClass> classes;
	for (const auto &entry : parent)
	{
		auto root = find_root(find_root, entry.first);
		auto &cls = classes[root];
		cls.columns.insert(entry.first);
		auto label_it = labels.find(entry.first);
		if (label_it != labels.end())
			cls.labels[entry.first] = label_it->second;
		auto type_it = column_types.find(entry.first);
		if (type_it != column_types.end())
			cls.column_types[entry.first] = type_it->second;
	}

	for (auto *expression : equalities)
	{
		if (!IsEqualityPredicate(expression) ||
			!CanPropagateNativeEquality(static_cast<BoundFunctionExpression *>(expression)))
		{
			continue;
		}
		ColumnBinding binding{};
		BoundConstantExpression *constant = nullptr;
		if (!IsColumnConstantEquality(expression, binding, constant) ||
			constant == nullptr || constant->IsNull())
		{
			continue;
		}

		auto root = find_root(find_root, MakeColumnBindingKey(binding));
		auto &cls = classes[root];
		if (!cls.has_constant)
		{
			cls.constant = constant->Clone();
			cls.has_constant = true;
		}
	}

	return classes;
}

std::map<size_t, std::vector<std::unique_ptr<Expression>>>
PredicatePropagation::BuildDisjunctiveConstantFilters(LogicalOperator *op) const
{
	std::map<size_t, std::vector<std::unique_ptr<Expression>>> filters;
	if (!op)
		return filters;

	auto process_expression = [&](Expression *expression) {
		if (!expression || expression->type != ExpressionType::BOUND_CONJUNCTION)
			return;
		std::vector<Expression *> branches;
		CollectDisjuncts(expression, branches);
		if (branches.size() < 2)
			return;

		std::set<size_t> all_tables;
		CollectReferencedTables(expression, all_tables);
		if (all_tables.size() < 2)
			return;

		struct BranchSummary {
			std::map<size_t, std::vector<Expression *>> by_table;
			std::map<ColumnBindingKey, std::vector<Expression *>> by_single_col;
			std::map<size_t, std::set<ColumnBindingKey>> cols_by_table;
		};

		std::vector<BranchSummary> summaries;
		summaries.reserve(branches.size());

		for (Expression *branch : branches)
		{
			std::vector<Expression *> conjuncts;
			CollectConjuncts(branch, conjuncts);

			size_t first_throwing_idx = conjuncts.size();
			for (size_t ci = 0; ci < conjuncts.size(); ++ci)
			{
				if (!IsGuaranteedNonThrowingOptimizerExpr(conjuncts[ci]) &&
					!IsExceptionFreeEnvelopeExpr(conjuncts[ci]))
				{
					first_throwing_idx = ci;
					break;
				}
			}

			BranchSummary summary;
			for (size_t ci = 0; ci < first_throwing_idx; ++ci)
			{
				Expression *conjunct = conjuncts[ci];
				std::set<size_t> tables;
				CollectReferencedTables(conjunct, tables);
				if (tables.size() != 1)
					continue;
				if (!IsExceptionFreeEnvelopeExpr(conjunct))
					continue;
				const size_t tid = *tables.begin();
				summary.by_table[tid].push_back(conjunct);

				std::set<ColumnBindingKey> cols;
				CollectReferencedColumnsForEnvelope(conjunct, cols);
				summary.cols_by_table[tid].insert(cols.begin(), cols.end());
				if (cols.size() == 1)
					summary.by_single_col[*cols.begin()].push_back(conjunct);
			}
			if (summary.by_table.empty())
				return;
			summaries.push_back(std::move(summary));
		}

		if (summaries.size() < 2)
			return;

		for (const auto &first_table_entry : summaries.front().by_table)
		{
			const size_t table_index = first_table_entry.first;
			bool present_in_all = true;
			std::set<ColumnBindingKey> union_table_cols;
			for (const auto &s : summaries)
			{
				if (s.by_table.find(table_index) == s.by_table.end())
				{
					present_in_all = false;
					break;
				}
				auto cit = s.cols_by_table.find(table_index);
				if (cit != s.cols_by_table.end())
					union_table_cols.insert(cit->second.begin(), cit->second.end());
			}
			if (!present_in_all)
				continue;

			if (union_table_cols.size() >= 2)
			{
				for (const auto &col_key : union_table_cols)
				{
					bool col_in_all = true;
					std::vector<std::vector<Expression *>> col_branch_lists;
					col_branch_lists.reserve(summaries.size());
					for (const auto &s : summaries)
					{
						auto it = s.by_single_col.find(col_key);
						if (it == s.by_single_col.end() || it->second.empty())
						{
							col_in_all = false;
							break;
						}
						col_branch_lists.push_back(it->second);
					}
					if (!col_in_all)
						continue;
					if (auto col_env = BuildDeduplicatedEnvelopeDisjunction(col_branch_lists))
						filters[table_index].push_back(std::move(col_env));
				}
			}

			std::vector<std::vector<Expression *>> table_branch_lists;
			table_branch_lists.reserve(summaries.size());
			for (const auto &s : summaries)
				table_branch_lists.push_back(s.by_table.at(table_index));
			if (auto table_env = BuildDeduplicatedEnvelopeDisjunction(table_branch_lists))
				filters[table_index].push_back(std::move(table_env));
		}
	};

	switch (op->type)
	{
		case LogicalOperatorType::LOGICAL_FILTER:
			for (auto &expression : static_cast<LogicalFilter *>(op)->expressions)
				process_expression(expression.get());
			break;
		case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
			auto *join = static_cast<LogicalComparisonJoin *>(op);
			if (join->join_type == JOIN_INNER && !join->null_keys_match)
			{
				for (auto &expression : join->conditions)
					process_expression(expression.get());
			}
			break;
		}
		default:
			break;
	}

	return filters;
}

std::map<size_t, std::vector<std::unique_ptr<Expression>>>
PredicatePropagation::BuildPropagatedFilters(
	const std::map<ColumnBindingKey, EqualityClass> &classes,
	const std::set<ColumnBindingKey> &direct_constant_bindings) const
{
	std::map<size_t, std::vector<std::unique_ptr<Expression>>> filters;

	for (const auto &entry : classes)
	{
		const auto &cls = entry.second;
		if (!cls.has_constant || !cls.constant || cls.constant->IsNull())
			continue;

		for (const auto &binding_key : cls.columns)
		{
			if (direct_constant_bindings.find(binding_key) != direct_constant_bindings.end())
				continue;

			auto label_it = cls.labels.find(binding_key);
			std::string table_name = label_it != cls.labels.end()
				? label_it->second.first
				: "t" + std::to_string(binding_key.table_index);
			std::string column_name = label_it != cls.labels.end()
				? label_it->second.second
				: "col" + std::to_string(binding_key.column_index + 1);

			auto type_it = cls.column_types.find(binding_key);
			const auto col_type =
				type_it != cls.column_types.end() ? type_it->second : cls.constant->return_type;
			if ((col_type.IsStringLike() && !col_type.SupportsByteHashEq()) ||
				(cls.constant->return_type.IsStringLike() &&
				 !cls.constant->return_type.SupportsByteHashEq()) ||
				col_type.TrimsTrailingSpaces() != cls.constant->return_type.TrimsTrailingSpaces())
			{
				continue;
			}
			auto column = std::make_unique<BoundColumnRefExpression>(
				ColumnBinding{TableIndex{binding_key.table_index},
							  ProjectionIndex{binding_key.column_index}},
				table_name,
				column_name,
				col_type);
			std::unique_ptr<BoundConstantExpression> constant;
			if (col_type == cls.constant->return_type)
			{
				constant = cls.constant->Clone();
			}
			else if (col_type.IsIntegral() && cls.constant->return_type.IsIntegral() &&
					 col_type.id != core::LogicalTypeId::BOOLEAN &&
					 cls.constant->return_type.id != core::LogicalTypeId::BOOLEAN &&
					 !cls.constant->IsNull())
			{
				int64_t iv = 0;
				if (!TryParseStrictInt64(cls.constant->Text(), iv))
					continue;
				if (col_type.id == core::LogicalTypeId::BIGINT)
				{
					constant = std::make_unique<BoundConstantExpression>(core::Value::Bigint(iv));
				}
				else if (col_type.id == core::LogicalTypeId::INTEGER &&
						 iv >= std::numeric_limits<int32_t>::min() &&
						 iv <= std::numeric_limits<int32_t>::max())
				{
					constant = std::make_unique<BoundConstantExpression>(
						core::Value::Integer(static_cast<int32_t>(iv)));
				}
				else if (col_type.id == core::LogicalTypeId::SMALLINT &&
						 iv >= std::numeric_limits<int16_t>::min() &&
						 iv <= std::numeric_limits<int16_t>::max())
				{
					constant = std::make_unique<BoundConstantExpression>(
						core::Value::Smallint(static_cast<int16_t>(iv)));
				}
				else
				{
					continue;
				}
			}
			else
			{
				continue;
			}
			filters[binding_key.table_index].push_back(
				MakeBoundComparison("=", std::move(column), std::move(constant)));
		}
	}

	return filters;
}

std::vector<std::unique_ptr<Expression>>
PredicatePropagation::BuildPropagatedEqualities(
	const std::map<ColumnBindingKey, EqualityClass> &classes,
	const std::set<std::string> &direct_column_equalities) const
{
	std::vector<std::unique_ptr<Expression>> equalities;

	auto make_pair_key = [](const ColumnBindingKey &left, const ColumnBindingKey &right) {
		const auto &first = left < right ? left : right;
		const auto &second = (&first == &left) ? right : left;
		return std::to_string(first.table_index) + "." + std::to_string(first.column_index) + "=" +
			   std::to_string(second.table_index) + "." + std::to_string(second.column_index);
	};

	for (const auto &entry : classes)
	{
		const auto &cls = entry.second;
		if (cls.columns.size() < 3)
			continue;

		std::vector<ColumnBindingKey> columns(cls.columns.begin(), cls.columns.end());
		for (size_t i = 0; i < columns.size(); ++i)
		{
			for (size_t j = i + 1; j < columns.size(); ++j)
			{
				if (columns[i].table_index == columns[j].table_index)
					continue;

				auto pair_key = make_pair_key(columns[i], columns[j]);
				if (direct_column_equalities.find(pair_key) != direct_column_equalities.end())
					continue;

				auto left_label = cls.labels.find(columns[i]);
				auto right_label = cls.labels.find(columns[j]);
				auto left_type_it = cls.column_types.find(columns[i]);
				auto right_type_it = cls.column_types.find(columns[j]);
				const auto fallback_type =
					cls.constant ? cls.constant->return_type : core::LogicalType::Invalid();
				const auto left_type =
					left_type_it != cls.column_types.end() ? left_type_it->second : fallback_type;
				const auto right_type =
					right_type_it != cls.column_types.end() ? right_type_it->second : fallback_type;
				if ((left_type.IsStringLike() && !left_type.SupportsByteHashEq()) ||
					(right_type.IsStringLike() && !right_type.SupportsByteHashEq()) ||
					left_type.TrimsTrailingSpaces() != right_type.TrimsTrailingSpaces())
				{
					continue;
				}
				auto left = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{columns[i].table_index},
								  ProjectionIndex{columns[i].column_index}},
					left_label != cls.labels.end()
						? left_label->second.first
						: "t" + std::to_string(columns[i].table_index),
					left_label != cls.labels.end()
						? left_label->second.second
						: "col" + std::to_string(columns[i].column_index + 1),
					left_type);
				auto right = std::make_unique<BoundColumnRefExpression>(
					ColumnBinding{TableIndex{columns[j].table_index},
								  ProjectionIndex{columns[j].column_index}},
					right_label != cls.labels.end()
						? right_label->second.first
						: "t" + std::to_string(columns[j].table_index),
					right_label != cls.labels.end()
						? right_label->second.second
						: "col" + std::to_string(columns[j].column_index + 1),
					right_type);
				equalities.push_back(MakeBoundComparison("=", std::move(left), std::move(right)));
			}
		}
	}

	return equalities;
}

std::unique_ptr<LogicalOperator>
PredicatePropagation::InjectFilters(
	std::unique_ptr<LogicalOperator> plan,
	std::map<size_t, std::vector<std::unique_ptr<Expression>>> &filters)
{
	if (!plan)
		return nullptr;

	VisitSafePredicateChildren(plan.get(), [&](std::unique_ptr<LogicalOperator> &child) {
		child = InjectFilters(std::move(child), filters);
	});

	if (plan->type == LogicalOperatorType::LOGICAL_GET)
	{
		auto *get = static_cast<LogicalGet *>(plan.get());
		auto it = filters.find(get->table_index.index);
		if (it != filters.end() && !it->second.empty())
		{
			for (auto &expression : it->second)
				AppendUniqueFilter(get->filters, std::move(expression));
			filters.erase(it);
		}
	}

	return plan;
}

std::unique_ptr<LogicalOperator>
PredicatePropagation::Rewrite(std::unique_ptr<LogicalOperator> plan)
{
	for (auto &child : plan->children)
		child = Rewrite(std::move(child));

	DeriveCrossSideConstantFilters(plan.get());

	if (plan->type != LogicalOperatorType::LOGICAL_FILTER &&
		plan->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
		plan->type != LogicalOperatorType::LOGICAL_COMPARISON_JOIN)
	{
		return plan;
	}
	if (plan->type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
		static_cast<LogicalComparisonJoin *>(plan.get())->join_type != JOIN_INNER)
	{
		return plan;
	}

	std::vector<Expression *> equalities;
	CollectEqualities(plan.get(), equalities);

	std::set<ColumnBindingKey> direct_constant_bindings;
	std::set<std::string> direct_column_equalities;
	auto make_pair_key = [](const ColumnBindingKey &left, const ColumnBindingKey &right) {
		const auto &first = left < right ? left : right;
		const auto &second = (&first == &left) ? right : left;
		return std::to_string(first.table_index) + "." + std::to_string(first.column_index) + "=" +
			   std::to_string(second.table_index) + "." + std::to_string(second.column_index);
	};
	for (auto *expression : equalities)
	{
		if (!IsEqualityPredicate(expression) ||
			!CanPropagateNativeEquality(static_cast<BoundFunctionExpression *>(expression)))
		{
			continue;
		}
		ColumnBinding binding{};
		BoundConstantExpression *constant = nullptr;
		if (IsColumnConstantEquality(expression, binding, constant) &&
			constant != nullptr && !constant->IsNull())
		{
			direct_constant_bindings.insert(MakeColumnBindingKey(binding));
			continue;
		}

		ColumnBinding left{};
		ColumnBinding right{};
		if (IsColumnColumnEquality(expression, left, right))
		{
			direct_column_equalities.insert(
				make_pair_key(MakeColumnBindingKey(left), MakeColumnBindingKey(right)));
		}
	}

	auto classes = BuildEqualityClasses(equalities);
	auto propagated_filters = BuildPropagatedFilters(classes, direct_constant_bindings);
	auto disjunctive_filters = BuildDisjunctiveConstantFilters(plan.get());
	for (auto &entry : disjunctive_filters)
	{
		auto &target = propagated_filters[entry.first];
		for (auto &expression : entry.second)
			target.push_back(std::move(expression));
	}
	plan = InjectFilters(std::move(plan), propagated_filters);

	auto propagated_equalities = BuildPropagatedEqualities(classes, direct_column_equalities);
	if (!propagated_equalities.empty())
		plan = MakeFilterNode(std::move(plan), std::move(propagated_equalities));
	return plan;
}

std::unique_ptr<LogicalOperator>
PredicatePropagation::Optimize(std::unique_ptr<LogicalOperator> plan)
{
	if (!plan)
		return nullptr;
	return Rewrite(std::move(plan));
}

}  // namespace yaap
