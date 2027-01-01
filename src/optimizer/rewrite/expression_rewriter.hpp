#pragma once

#include "optimizer/analysis/binding_analysis.hpp"

#include <map>
#include <memory>

namespace yaap {

std::unique_ptr<Expression> CloneExpressionWithExpressionReplacements(
	const Expression *expression,
	const std::map<BindingKey, Expression *> &replacements);

std::unique_ptr<Expression> CloneExpressionWithBindingReplacements(
	const Expression *expression,
	const std::map<BindingKey, ColumnBinding> &replacements);

std::unique_ptr<Expression> SubstituteBindingsWithExprMap(
	const Expression *expr,
	const std::map<BindingKey, const Expression *> &subst_map,
	bool &ok);

void ReplaceExpressionBindingsInPlace(
	std::unique_ptr<Expression> &expression,
	const std::map<BindingKey, Expression *> &replacements);

void RemapExpressionBindingsInPlace(
	Expression *expression,
	const std::map<BindingKey, ColumnBinding> &replacements);

}  // namespace yaap
