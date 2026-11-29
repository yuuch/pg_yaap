#include "parallel/pipeline/yaap_pipeline_init_internal.hpp"

extern "C" {
#include "storage/dsm.h"
#include "storage/shm_toc.h"
}

#include "parallel/pipeline/dsm_control.hpp"

#include <cerrno>
#include <cstdlib>

namespace pg_yaap::optimizer_translator_detail {

bool
LookupCachedOptimizerExpr(const Expression *expr,
						  const std::vector<MaterializedOptExpr> *cache,
						  int8_t &out_scale,
						  uint8_t &out_slot)
{
	if (cache == nullptr)
		return false;
	for (const auto &entry : *cache)
	{
		if (entry.expr == expr)
		{
			out_scale = entry.scale;
			out_slot = entry.slot;
			return true;
		}
	}
	return false;
}

bool
AppendScaleProjectStep(uint8_t input_slot,
					   int8_t input_scale,
					   int8_t target_scale,
					   std::vector<ProjectStep> &steps,
					   uint8_t &next_int64_slot,
					   uint8_t &out_slot)
{
	if (input_scale == target_scale)
	{
		out_slot = input_slot;
		return true;
	}
	int64_t factor = 0;
	const int delta = static_cast<int>(target_scale) - static_cast<int>(input_scale);
	if (!Pow10Int64(std::abs(delta), factor) || next_int64_slot >= kDataChunkMaxSlots)
		return false;
	out_slot = next_int64_slot++;
	steps.push_back(ProjectStep{
		ProjectOp::NUMERIC_SCALE_VAR_CONST,
		input_slot,
		0,
		out_slot,
		delta >= 0 ? factor : -factor});
	return true;
}

static inline bool
IsStringTypeOid(Oid oid)
{
	return oid == TEXTOID || oid == VARCHAROID || oid == BPCHAROID;
}

static bool
TryParseInt64Const(const BoundConstantExpression *c, int64_t &out)
{
	if (c == nullptr || c->is_null)
		return false;
	const char *ptr = c->value.c_str();
	char *end = nullptr;
	errno = 0;
	long long parsed = std::strtoll(ptr, &end, 10);
	if (errno != 0 || end == ptr)
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0')
		return false;
	out = static_cast<int64_t>(parsed);
	return true;
}

static inline int64_t
PackStringPoolSlice(std::vector<char> &pool, const std::string &s)
{
	const uint32_t off = static_cast<uint32_t>(pool.size());
	const uint32_t len = static_cast<uint32_t>(s.size());
	if (len > 0)
		pool.insert(pool.end(), s.begin(), s.end());
	return static_cast<int64_t>(static_cast<uint64_t>(off) | (static_cast<uint64_t>(len) << 32));
}

static bool
LowerStringOperand(const Expression *expr,
				   std::vector<ProjectStep> &steps,
				   std::vector<char> *string_consts,
				   uint8_t &next_slot,
				   const std::vector<ColumnRef> &cols,
				   const std::vector<ColumnSchema> &schema,
				   uint8_t &out_slot,
				   bool *out_is_bpchar = nullptr)
{
	if (out_is_bpchar != nullptr)
		*out_is_bpchar = false;
	if (expr == nullptr)
		return false;
	const Expression *unwrapped = UnwrapTransparentCastExpr(expr);
	if (unwrapped == nullptr)
		return false;
	if (const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(unwrapped))
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(col_expr->binding, cols, schema, ref, col) ||
			col == nullptr || col->decode_kind != ColumnDecodeKind::STRING_REF)
			return false;
		out_slot = col->chunk_slot;
		if (out_is_bpchar != nullptr)
			*out_is_bpchar = (col->type_oid == BPCHAROID);
		return true;
	}
	if (string_consts == nullptr)
		return false;
	return LowerProjectionStringExpr(unwrapped, steps, *string_consts, next_slot, cols, schema, out_slot);
}

static bool
LowerProjectionNumericCompare(const BoundFunctionExpression *func,
							  std::vector<ProjectStep> &steps,
							  std::vector<char> *string_consts,
							  uint8_t &next_slot,
							  const std::vector<ColumnRef> &cols,
							  const std::vector<ColumnSchema> &schema,
							  uint8_t &out_slot)
{
	if (func == nullptr || func->children.size() != 2 || next_slot >= kDataChunkMaxSlots)
		return false;
	ProjectOp const_op = ProjectOp::COPY_VAR;
	ProjectOp var_op = ProjectOp::COPY_VAR;
	if (func->function_name == "<") { const_op = ProjectOp::INT64_LT_VAR_CONST; var_op = ProjectOp::INT64_LT_VAR_VAR; }
	else if (func->function_name == "<=") { const_op = ProjectOp::INT64_LE_VAR_CONST; var_op = ProjectOp::INT64_LE_VAR_VAR; }
	else if (func->function_name == "=") { const_op = ProjectOp::INT64_EQ_VAR_CONST; var_op = ProjectOp::INT64_EQ_VAR_VAR; }
	else if (func->function_name == ">=") { const_op = ProjectOp::INT64_GE_VAR_CONST; var_op = ProjectOp::INT64_GE_VAR_VAR; }
	else if (func->function_name == ">") { const_op = ProjectOp::INT64_GT_VAR_CONST; var_op = ProjectOp::INT64_GT_VAR_VAR; }
	else if (func->function_name == "<>" || func->function_name == "!=") { const_op = ProjectOp::INT64_NE_VAR_CONST; var_op = ProjectOp::INT64_NE_VAR_VAR; }
	else return false;

	auto unwrap_date_or_cast = [](const Expression *e) -> const Expression *
	{
		while (e != nullptr)
		{
			e = UnwrapTransparentCastExpr(e);
			const auto *fn = dynamic_cast<const BoundFunctionExpression *>(e);
			if (fn != nullptr && fn->children.size() == 1 && fn->function_name == "date")
			{
				e = fn->children[0].get();
				continue;
			}
			break;
		}
		return e;
	};
	auto flip_const_op = [](ProjectOp op) -> ProjectOp
	{
		switch (op)
		{
			case ProjectOp::INT64_LT_VAR_CONST: return ProjectOp::INT64_GT_VAR_CONST;
			case ProjectOp::INT64_LE_VAR_CONST: return ProjectOp::INT64_GE_VAR_CONST;
			case ProjectOp::INT64_GE_VAR_CONST: return ProjectOp::INT64_LE_VAR_CONST;
			case ProjectOp::INT64_GT_VAR_CONST: return ProjectOp::INT64_LT_VAR_CONST;
			default: return op;
		}
	};
	auto try_lower_date_cmp = [&](const Expression *col_side, const Expression *const_side, ProjectOp op) -> bool
	{
		const auto *dcol_expr = dynamic_cast<const BoundColumnRefExpression *>(unwrap_date_or_cast(col_side));
		if (dcol_expr == nullptr)
			return false;
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(dcol_expr->binding, cols, schema, ref, col) || col == nullptr)
			return false;
		if (col->decode_kind != ColumnDecodeKind::INT32_DATE &&
			!(col->decode_kind == ColumnDecodeKind::INT64_INT8 && col->type_oid == DATEOID))
			return false;
		DateADT date_val = 0;
		if (!EvaluateDateExpression(const_side, date_val))
			return false;
		uint8_t input_slot = col->chunk_slot;
		if (col->decode_kind == ColumnDecodeKind::INT32_DATE)
		{
			if (next_slot >= kDataChunkMaxSlots)
				return false;
			input_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, col->chunk_slot, 0, input_slot, 0});
		}
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{op, input_slot, 0, out_slot, static_cast<int64_t>(date_val)});
		return true;
	};
	if (try_lower_date_cmp(func->children[0].get(), func->children[1].get(), const_op) ||
		try_lower_date_cmp(func->children[1].get(), func->children[0].get(), flip_const_op(const_op)))
		return true;

	const auto *lhs_col = dynamic_cast<const BoundColumnRefExpression *>(UnwrapTransparentCastExpr(func->children[0].get()));
	const auto *rhs_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
	if (lhs_col != nullptr && rhs_const != nullptr && !rhs_const->is_null)
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (LookupBindingColumn(lhs_col->binding, cols, schema, ref, col) && col != nullptr &&
			(col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			 col->decode_kind == ColumnDecodeKind::INT64_INT8 ||
			 col->decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED))
		{
			int64_t const_value = 0;
			bool ok = false;
			if (col->decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED)
			{
				int8_t scale = 0;
				ok = ColumnNumericScale(*col, scale) && ScaleConstantToTargetScale(rhs_const, scale, const_value);
			}
			else
			{
				ok = TryParseInt64Const(rhs_const, const_value);
			}
			if (ok)
			{
				uint8_t input_slot = col->chunk_slot;
				if (col->decode_kind == ColumnDecodeKind::INT32_INT4)
				{
					if (next_slot >= kDataChunkMaxSlots)
						return false;
					input_slot = next_slot++;
					steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, col->chunk_slot, 0, input_slot, 0});
				}
				if (next_slot >= kDataChunkMaxSlots)
					return false;
				out_slot = next_slot++;
				steps.push_back(ProjectStep{const_op, input_slot, 0, out_slot, const_value});
				return true;
			}
		}
	}

	/* General numeric / timestamp / expression comparison: lower both sides and align scale. */
	const size_t saved_steps = steps.size();
	const size_t saved_consts = string_consts != nullptr ? string_consts->size() : 0;
	const uint8_t saved_slot = next_slot;
	auto rollback = [&]() {
		steps.resize(saved_steps);
		if (string_consts != nullptr)
			string_consts->resize(saved_consts);
		next_slot = saved_slot;
		return false;
	};

	int8_t lhs_scale = 0;
	int8_t rhs_scale = 0;
	uint8_t lhs_slot = 0;
	uint8_t rhs_slot = 0;
	if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, nullptr, lhs_scale, lhs_slot, true, string_consts) ||
		!LowerOptimizerExpr(func->children[1].get(), steps, next_slot, cols, schema, nullptr, rhs_scale, rhs_slot, true, string_consts))
		return rollback();

	const int8_t target_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
	uint8_t lhs_aligned = lhs_slot;
	uint8_t rhs_aligned = rhs_slot;
	if (!AppendScaleProjectStep(lhs_slot, lhs_scale, target_scale, steps, next_slot, lhs_aligned) ||
		!AppendScaleProjectStep(rhs_slot, rhs_scale, target_scale, steps, next_slot, rhs_aligned) ||
		next_slot >= kDataChunkMaxSlots)
		return rollback();

	out_slot = next_slot++;
	steps.push_back(ProjectStep{var_op, lhs_aligned, rhs_aligned, out_slot, 0});
	return true;
}

static const BoundColumnRefExpression *
UnwrapPrefixBaseColumn(const Expression *expr)
{
	return UnwrapTransparentCastColumn(expr);
}

bool
LowerProjectionConstant(const BoundConstantExpression *constant,
						std::vector<ProjectStep> &steps,
						uint8_t &next_slot,
						int8_t &out_scale,
						uint8_t &out_slot)
{
	if (constant == nullptr || next_slot >= kDataChunkMaxSlots)
		return false;
	if (constant->is_null)
	{
		out_slot = next_slot++;
		out_scale = 0;
		steps.push_back(ProjectStep{ProjectOp::CONST_NULL_INT64, 0, 0, out_slot, 0});
		return true;
	}
	int64_t value = 0;
	int8_t scale = 0;
	if (pg_strcasecmp(constant->value.c_str(), "true") == 0)
		value = 1;
	else if (pg_strcasecmp(constant->value.c_str(), "false") == 0)
		value = 0;
	else if (constant->value.find('.') != std::string::npos)
	{
		if (!ScaleNumericConstantToInt64(constant, scale, value))
			return false;
	}
	else if (!TryParseInt64Const(constant, value))
	{
		return false;
	}
	out_slot = next_slot++;
	out_scale = scale;
	steps.push_back(ProjectStep{ProjectOp::CONST_INT64, 0, 0, out_slot, value});
	return true;
}

bool
LowerProjectionStringCompare(const BoundFunctionExpression *func,
							 std::vector<ProjectStep> &steps,
							 std::vector<char> *string_consts,
							 uint8_t &next_slot,
							 const std::vector<ColumnRef> &cols,
							 const std::vector<ColumnSchema> &schema,
							 uint8_t &out_slot)
{
	if (func == nullptr || func->children.size() != 2)
		return false;
	const bool is_eq = (func->function_name == "=");
	const bool is_ne = (func->function_name == "<>" || func->function_name == "!=");
	if (!is_eq && !is_ne)
		return false;

	const size_t saved_steps = steps.size();
	const size_t saved_consts = string_consts != nullptr ? string_consts->size() : 0;
	const uint8_t saved_slot = next_slot;
	auto rollback = [&]() {
		steps.resize(saved_steps);
		if (string_consts != nullptr)
			string_consts->resize(saved_consts);
		next_slot = saved_slot;
		return false;
	};

	uint8_t lhs_slot = 0;
	bool lhs_bpchar = false;
	if (!LowerStringOperand(func->children[0].get(), steps, string_consts, next_slot, cols, schema, lhs_slot, &lhs_bpchar))
		return rollback();

	const Expression *rhs_unwrapped = UnwrapTransparentCastExpr(func->children[1].get());
	if (const auto *rhs_const = dynamic_cast<const BoundConstantExpression *>(rhs_unwrapped))
	{
		if (rhs_const->is_null || next_slot >= kDataChunkMaxSlots)
			return rollback();
		uint8_t const_len = 0;
		int64_t const_value = 0;
		if (TryExtractShortStringConst(rhs_const, const_len, const_value))
		{
			uint8_t encoded_len = const_len;
			if (lhs_bpchar)
				encoded_len |= 0x80;
			out_slot = next_slot++;
			steps.push_back(ProjectStep{
				is_eq ? ProjectOp::STRING_EQ_VAR_CONST : ProjectOp::STRING_NE_VAR_CONST,
				lhs_slot,
				encoded_len,
				out_slot,
				const_value});
			return true;
		}
		if (string_consts == nullptr)
			return rollback();
		const int64_t packed = PackStringPoolSlice(*string_consts, rhs_const->value);
		out_slot = next_slot++;
		steps.push_back(ProjectStep{
			is_eq ? ProjectOp::STRING_EQ_VAR_POOL_CONST : ProjectOp::STRING_NE_VAR_POOL_CONST,
			lhs_slot,
			lhs_bpchar ? static_cast<uint8_t>(0x80) : static_cast<uint8_t>(0),
			out_slot,
			packed});
		return true;
	}

	uint8_t rhs_slot = 0;
	bool rhs_bpchar = false;
	if (!LowerStringOperand(rhs_unwrapped, steps, string_consts, next_slot, cols, schema, rhs_slot, &rhs_bpchar) ||
		next_slot >= kDataChunkMaxSlots)
		return rollback();
	out_slot = next_slot++;
	steps.push_back(ProjectStep{
		is_eq ? ProjectOp::STRING_EQ_VAR_VAR : ProjectOp::STRING_NE_VAR_VAR,
		lhs_slot,
		rhs_slot,
		out_slot,
		(lhs_bpchar || rhs_bpchar) ? 1 : 0});
	return true;
}

bool
LowerProjectionStringLike(const BoundFunctionExpression *func,
						  std::vector<ProjectStep> &steps,
						  std::vector<char> *string_consts,
						  uint8_t &next_slot,
						  const std::vector<ColumnRef> &cols,
						  const std::vector<ColumnSchema> &schema,
						  uint8_t &out_slot)
{
	if (func == nullptr || func->children.size() != 2)
		return false;
	bool negate = false;
	bool case_insensitive = false;
	if (func->function_name == "~~") { negate = false; case_insensitive = false; }
	else if (func->function_name == "!~~") { negate = true; case_insensitive = false; }
	else if (func->function_name == "~~*") { negate = false; case_insensitive = true; }
	else if (func->function_name == "!~~*") { negate = true; case_insensitive = true; }
	else return false;

	const auto *rhs = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
	if (rhs == nullptr || rhs->is_null)
		return false;

	const size_t saved_steps = steps.size();
	const size_t saved_consts = string_consts != nullptr ? string_consts->size() : 0;
	const uint8_t saved_slot = next_slot;
	auto rollback = [&]() {
		steps.resize(saved_steps);
		if (string_consts != nullptr)
			string_consts->resize(saved_consts);
		next_slot = saved_slot;
		return false;
	};

	uint8_t lhs_slot = 0;
	if (!LowerStringOperand(func->children[0].get(), steps, string_consts, next_slot, cols, schema, lhs_slot) ||
		next_slot >= kDataChunkMaxSlots)
		return rollback();

	bool prefix = false;
	std::string match;
	if (!negate && !case_insensitive && TryExtractLikePattern(rhs, prefix, match) && prefix && match.size() <= 8)
	{
		int64_t packed = 0;
		if (!match.empty())
			std::memcpy(&packed, match.data(), match.size());
		out_slot = next_slot++;
		steps.push_back(ProjectStep{
			ProjectOp::STRING_PREFIX_LIKE,
			lhs_slot,
			static_cast<uint8_t>(match.size()),
			out_slot,
			packed});
		return true;
	}

	if (string_consts == nullptr)
		return rollback();
	const int64_t packed = PackStringPoolSlice(*string_consts, rhs->value);
	const uint8_t flags = static_cast<uint8_t>((negate ? 0x01 : 0) | (case_insensitive ? 0x02 : 0));
	out_slot = next_slot++;
	steps.push_back(ProjectStep{
		ProjectOp::STRING_LIKE_PATTERN,
		lhs_slot,
		flags,
		out_slot,
		packed});
	return true;
}

bool
LowerProjectionStringPrefixSlice(const BoundFunctionExpression *func,
								 std::vector<ProjectStep> &steps,
								 uint8_t &next_slot,
								 const std::vector<ColumnRef> &cols,
								 const std::vector<ColumnSchema> &schema,
								 uint8_t &out_slot)
{
	if (func == nullptr || func->function_name != "prefix_slice" || func->children.size() != 2 || next_slot >= kDataChunkMaxSlots)
		return false;
	const auto *lhs = UnwrapPrefixBaseColumn(func->children[0].get());
	const auto *len = dynamic_cast<const BoundConstantExpression *>(func->children[1].get());
	if (lhs == nullptr || len == nullptr)
		return false;
	ColumnRef ref{};
	const ColumnSchema *col = nullptr;
	if (!LookupBindingColumn(lhs->binding, cols, schema, ref, col) || col == nullptr || col->decode_kind != ColumnDecodeKind::STRING_REF)
		return false;
	int64_t parsed = 0;
	if (!TryParseInt64Const(len, parsed) || parsed <= 0 || parsed > 255)
		return false;
	out_slot = next_slot++;
	steps.push_back(ProjectStep{
		ProjectOp::STRING_PREFIX_SLICE,
		col->chunk_slot,
		static_cast<uint8_t>(parsed),
		out_slot,
		0});
	return true;
}

bool
LowerOptimizerBoolExpr(const Expression *expr,
					   std::vector<ProjectStep> &steps,
					   std::vector<char> *string_consts,
					   uint8_t &next_slot,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   uint8_t &out_slot)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *c = static_cast<const BoundConstantExpression *>(expr);
		if (c->is_null || next_slot >= kDataChunkMaxSlots)
			return false;
		int64_t val = 0;
		if (pg_strcasecmp(c->value.c_str(), "true") == 0 || c->value == "t")
			val = 1;
		else if (pg_strcasecmp(c->value.c_str(), "false") == 0 || c->value == "f")
			val = 0;
		else
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::CONST_INT64, 0, 0, out_slot, val});
		return true;
	}
	if (expr->type == ExpressionType::BOUND_COLUMN_REF)
	{
		const auto *col_expr = static_cast<const BoundColumnRefExpression *>(expr);
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(col_expr->binding, cols, schema, ref, col) || col == nullptr)
			return false;
		if (col->type_oid != BOOLOID)
			return false;
		if (col->decode_kind == ColumnDecodeKind::INT32_INT4)
		{
			if (next_slot >= kDataChunkMaxSlots)
				return false;
			out_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, col->chunk_slot, 0, out_slot, 0});
			return true;
		}
		if (col->decode_kind == ColumnDecodeKind::INT64_INT8)
		{
			out_slot = col->chunk_slot;
			return true;
		}
		return false;
	}
	if (expr->type == ExpressionType::BOUND_FUNCTION)
	{
		const auto *func = static_cast<const BoundFunctionExpression *>(expr);
		if ((func->function_name == "is_null" || func->function_name == "is_not_null") &&
			func->children.size() == 1 && next_slot < kDataChunkMaxSlots)
		{
			const bool is_null_op = (func->function_name == "is_null");
			uint8_t arg_slot = 0;
			bool got_arg = false;
			const Expression *unwrapped = UnwrapTransparentCastExpr(func->children[0].get());
			if (const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(unwrapped))
			{
				ColumnRef ref{};
				const ColumnSchema *col = nullptr;
				if (LookupBindingColumn(col_expr->binding, cols, schema, ref, col) && col != nullptr)
				{
					arg_slot = col->chunk_slot;
					got_arg = true;
				}
			}
			else
			{
				int8_t dummy_scale = 0;
				if (LowerStringOperand(unwrapped, steps, string_consts, next_slot, cols, schema, arg_slot) ||
					LowerOptimizerExpr(unwrapped, steps, next_slot, cols, schema, nullptr, dummy_scale, arg_slot, true, string_consts))
					got_arg = true;
			}
			if (got_arg && next_slot < kDataChunkMaxSlots)
			{
				out_slot = next_slot++;
				steps.push_back(ProjectStep{
					is_null_op ? ProjectOp::IS_NULL_VAR : ProjectOp::IS_NOT_NULL_VAR,
					arg_slot, 0, out_slot, 0});
				return true;
			}
		}
		if (LowerProjectionStringLike(func, steps, string_consts, next_slot, cols, schema, out_slot) ||
			LowerProjectionStringCompare(func, steps, string_consts, next_slot, cols, schema, out_slot) ||
			LowerProjectionNumericCompare(func, steps, string_consts, next_slot, cols, schema, out_slot))
			return true;
		return false;
	}
	if (expr->type != ExpressionType::BOUND_CONJUNCTION)
		return false;
	const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
	if (conj->children.empty())
		return false;
	if (conj->bool_expr_type == NOT_EXPR)
	{
		if (conj->children.size() != 1 || next_slot >= kDataChunkMaxSlots)
			return false;
		uint8_t child_slot = 0;
		if (!LowerOptimizerBoolExpr(conj->children[0].get(), steps, string_consts, next_slot, cols, schema, child_slot))
			return false;
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::BOOL_NOT_VAR, child_slot, 0, out_slot, 0});
		return true;
	}
	const uint8_t base_slot = next_slot;
	uint8_t left_slot = 0;
	if (!LowerOptimizerBoolExpr(conj->children[0].get(), steps, string_consts, next_slot, cols, schema, left_slot))
		return false;
	if (conj->children.size() == 1)
	{
		out_slot = left_slot;
		return true;
	}
	uint8_t acc_slot = left_slot;
	if (acc_slot < base_slot)
	{
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		acc_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::COPY_VAR, left_slot, 0, acc_slot, 0});
	}
	else if (acc_slot != base_slot)
	{
		steps.push_back(ProjectStep{ProjectOp::COPY_VAR, left_slot, 0, base_slot, 0});
		acc_slot = base_slot;
	}
	const uint8_t scratch_slot = static_cast<uint8_t>(acc_slot + 1);
	for (size_t i = 1; i < conj->children.size(); ++i)
	{
		next_slot = scratch_slot;
		uint8_t right_slot = 0;
		if (!LowerOptimizerBoolExpr(conj->children[i].get(), steps, string_consts, next_slot, cols, schema, right_slot))
			return false;
		steps.push_back(ProjectStep{
			conj->bool_expr_type == AND_EXPR ? ProjectOp::BOOL_AND_VAR_VAR : ProjectOp::BOOL_OR_VAR_VAR,
			acc_slot,
			right_slot,
			acc_slot,
			0});
	}
	next_slot = scratch_slot;
	out_slot = acc_slot;
	return true;
}

static bool
LowerSimpleCaseEquality(const Expression *base_expr,
						const Expression *when_val_expr,
						std::vector<ProjectStep> &steps,
						std::vector<char> *string_consts,
						uint8_t &next_slot,
						const std::vector<ColumnRef> &cols,
						const std::vector<ColumnSchema> &schema,
						uint8_t &out_cond_slot)
{
	Oid base_oid = InvalidOid;
	int32 base_typmod = -1;
	int8_t base_scale = 0;
	if (!InferProjectionExprSchema(base_expr, cols, schema, base_oid, base_typmod, base_scale))
		return false;
	if (IsStringTypeOid(base_oid))
	{
		uint8_t lhs_slot = 0;
		bool lhs_bpchar = false;
		if (!LowerStringOperand(base_expr, steps, string_consts, next_slot, cols, schema, lhs_slot, &lhs_bpchar))
			return false;
		const Expression *rhs_unwrapped = UnwrapTransparentCastExpr(when_val_expr);
		if (const auto *rhs_const = dynamic_cast<const BoundConstantExpression *>(rhs_unwrapped))
		{
			if (rhs_const->is_null || next_slot >= kDataChunkMaxSlots)
				return false;
			uint8_t const_len = 0;
			int64_t const_value = 0;
			if (TryExtractShortStringConst(rhs_const, const_len, const_value))
			{
				out_cond_slot = next_slot++;
				steps.push_back(ProjectStep{ProjectOp::STRING_EQ_VAR_CONST, lhs_slot,
					static_cast<uint8_t>(const_len | (lhs_bpchar ? 0x80 : 0)), out_cond_slot, const_value});
				return true;
			}
			if (string_consts == nullptr)
				return false;
			const int64_t packed = PackStringPoolSlice(*string_consts, rhs_const->value);
			out_cond_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_EQ_VAR_POOL_CONST, lhs_slot,
				lhs_bpchar ? static_cast<uint8_t>(0x80) : static_cast<uint8_t>(0), out_cond_slot, packed});
			return true;
		}
		uint8_t rhs_slot = 0;
		bool rhs_bpchar = false;
		if (!LowerStringOperand(rhs_unwrapped, steps, string_consts, next_slot, cols, schema, rhs_slot, &rhs_bpchar) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_cond_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_EQ_VAR_VAR, lhs_slot, rhs_slot, out_cond_slot,
			(lhs_bpchar || rhs_bpchar) ? 1 : 0});
		return true;
	}
	int8_t lhs_scale = 0, rhs_scale = 0;
	uint8_t lhs_slot = 0, rhs_slot = 0;
	if (!LowerOptimizerExpr(base_expr, steps, next_slot, cols, schema, nullptr, lhs_scale, lhs_slot, true, string_consts) ||
		!LowerOptimizerExpr(when_val_expr, steps, next_slot, cols, schema, nullptr, rhs_scale, rhs_slot, true, string_consts))
		return false;
	const int8_t target_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
	uint8_t lhs_aligned = lhs_slot, rhs_aligned = rhs_slot;
	if (!AppendScaleProjectStep(lhs_slot, lhs_scale, target_scale, steps, next_slot, lhs_aligned) ||
		!AppendScaleProjectStep(rhs_slot, rhs_scale, target_scale, steps, next_slot, rhs_aligned) ||
		next_slot >= kDataChunkMaxSlots)
		return false;
	out_cond_slot = next_slot++;
	steps.push_back(ProjectStep{ProjectOp::INT64_EQ_VAR_VAR, lhs_aligned, rhs_aligned, out_cond_slot, 0});
	return true;
}

bool
LowerProjectionStringExpr(const Expression *expr,
						  std::vector<ProjectStep> &steps,
						  std::vector<char> &string_consts,
						  uint8_t &next_slot,
						  const std::vector<ColumnRef> &cols,
						  const std::vector<ColumnSchema> &schema,
						  uint8_t &out_slot)
{
	if (expr == nullptr)
		return false;
	const size_t saved_steps = steps.size();
	const size_t saved_consts = string_consts.size();
	const uint8_t saved_slot = next_slot;
	auto rollback = [&]() {
		steps.resize(saved_steps);
		string_consts.resize(saved_consts);
		next_slot = saved_slot;
		return false;
	};

	const Expression *unwrapped = UnwrapTransparentCastExpr(expr);
	if (unwrapped == nullptr)
		return rollback();

	if (const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(unwrapped))
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(col_expr->binding, cols, schema, ref, col) ||
			col == nullptr || col->decode_kind != ColumnDecodeKind::STRING_REF)
			return rollback();
		out_slot = col->chunk_slot;
		return true;
	}

	if (const auto *const_expr = dynamic_cast<const BoundConstantExpression *>(unwrapped))
	{
		if (next_slot >= kDataChunkMaxSlots)
			return rollback();
		if (const_expr->is_null)
		{
			out_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_CONST, 1, 0, out_slot, 0});
			return true;
		}
		const int64_t packed = PackStringPoolSlice(string_consts, const_expr->value);
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_CONST, 0, 0, out_slot, packed});
		return true;
	}

	if (unwrapped->type != ExpressionType::BOUND_FUNCTION)
		return rollback();
	const auto *func = static_cast<const BoundFunctionExpression *>(unwrapped);

	if (func->function_name == "cast_to_text" && func->children.size() == 1)
	{
		int8_t in_scale = 0;
		uint8_t in_slot = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, nullptr,
								in_scale, in_slot, true, &string_consts) ||
			next_slot >= kDataChunkMaxSlots)
			return rollback();
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::INT_TO_STRING, in_slot,
			static_cast<uint8_t>(in_scale > 0 ? in_scale : 0), out_slot, 0});
		return true;
	}

	if (func->function_name == "prefix_slice")
	{
		if (!LowerProjectionStringPrefixSlice(func, steps, next_slot, cols, schema, out_slot))
			return rollback();
		return true;
	}

	if (pg_strcasecmp(func->function_name.c_str(), "regexp_replace") == 0)
	{
		if (func->children.size() != 3 || next_slot >= kDataChunkMaxSlots)
			return rollback();
		uint8_t src_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, src_slot))
			return rollback();
		const auto *pat_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
		const auto *repl_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[2].get()));
		if (pat_const == nullptr || repl_const == nullptr || pat_const->is_null || repl_const->is_null)
			return rollback();
		const size_t pat_off = string_consts.size();
		const size_t pat_len = pat_const->value.size();
		string_consts.insert(string_consts.end(), pat_const->value.begin(), pat_const->value.end());
		const size_t repl_off = string_consts.size();
		const size_t repl_len = repl_const->value.size();
		string_consts.insert(string_consts.end(), repl_const->value.begin(), repl_const->value.end());
		if (pat_off > 0xFFFFu || pat_len > 0xFFFFu || repl_off > 0xFFFFu || repl_len > 0xFFFFu || next_slot >= kDataChunkMaxSlots)
			return rollback();
		const uint64_t packed =
			(static_cast<uint64_t>(pat_off) & 0xFFFFu) |
			((static_cast<uint64_t>(pat_len) & 0xFFFFu) << 16) |
			((static_cast<uint64_t>(repl_off) & 0xFFFFu) << 32) |
			((static_cast<uint64_t>(repl_len) & 0xFFFFu) << 48);
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_REGEXP_REPLACE, src_slot, 0, out_slot, static_cast<int64_t>(packed)});
		return true;
	}

	if (pg_strcasecmp(func->function_name.c_str(), "btrim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "trim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "ltrim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "rtrim") == 0)
	{
		if (func->children.size() != 1 && func->children.size() != 2)
			return rollback();
		uint8_t src_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, src_slot) ||
			next_slot >= kDataChunkMaxSlots)
			return rollback();
		uint8_t mode = 0;
		if (pg_strcasecmp(func->function_name.c_str(), "ltrim") == 0) mode = 1;
		else if (pg_strcasecmp(func->function_name.c_str(), "rtrim") == 0) mode = 2;
		int64_t packed = static_cast<int64_t>(0xFFFFFFFFu); /* default space */
		if (func->children.size() == 2)
		{
			const auto *chars_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
			if (chars_const == nullptr || chars_const->is_null)
				return rollback();
			packed = PackStringPoolSlice(string_consts, chars_const->value);
		}
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_BTRIM, src_slot, mode, out_slot, packed});
		return true;
	}

	if (pg_strcasecmp(func->function_name.c_str(), "replace") == 0)
	{
		if (func->children.size() != 3)
			return rollback();
		uint8_t src_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, src_slot))
			return rollback();
		const auto *from_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
		const auto *to_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[2].get()));
		if (from_const == nullptr || to_const == nullptr || from_const->is_null || to_const->is_null)
			return rollback();
		const size_t from_off = string_consts.size();
		const size_t from_len = from_const->value.size();
		string_consts.insert(string_consts.end(), from_const->value.begin(), from_const->value.end());
		const size_t to_off = string_consts.size();
		const size_t to_len = to_const->value.size();
		string_consts.insert(string_consts.end(), to_const->value.begin(), to_const->value.end());
		if (from_off > 0xFFFFu || from_len > 0xFFFFu || to_off > 0xFFFFu || to_len > 0xFFFFu || next_slot >= kDataChunkMaxSlots)
			return rollback();
		const uint64_t packed =
			(static_cast<uint64_t>(from_off) & 0xFFFFu) |
			((static_cast<uint64_t>(from_len) & 0xFFFFu) << 16) |
			((static_cast<uint64_t>(to_off) & 0xFFFFu) << 32) |
			((static_cast<uint64_t>(to_len) & 0xFFFFu) << 48);
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_REPLACE, src_slot, 0, out_slot, static_cast<int64_t>(packed)});
		return true;
	}

	if ((pg_strcasecmp(func->function_name.c_str(), "lower") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "upper") == 0) &&
		func->children.size() == 1)
	{
		uint8_t src_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, src_slot) ||
			next_slot >= kDataChunkMaxSlots)
			return rollback();
		out_slot = next_slot++;
		steps.push_back(ProjectStep{
			pg_strcasecmp(func->function_name.c_str(), "lower") == 0 ? ProjectOp::STRING_LOWER : ProjectOp::STRING_UPPER,
			src_slot, 0, out_slot, 0});
		return true;
	}

	if ((pg_strcasecmp(func->function_name.c_str(), "substring") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "substr") == 0) &&
		(func->children.size() == 2 || func->children.size() == 3))
	{
		uint8_t src_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, src_slot))
			return rollback();
		int64_t start_val = 1;
		int64_t len_val = -1;
		const auto *start_c = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
		if (!TryParseInt64Const(start_c, start_val))
			return rollback();
		if (func->children.size() == 3)
		{
			const auto *len_c = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[2].get()));
			if (!TryParseInt64Const(len_c, len_val) || len_val < 0)
				return rollback();
		}
		if (next_slot >= kDataChunkMaxSlots)
			return rollback();
		const uint64_t packed =
			static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(start_val))) |
			(static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(len_val))) << 32);
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_SUBSTRING, src_slot, 0, out_slot, static_cast<int64_t>(packed)});
		return true;
	}

	if ((func->function_name == "||" || pg_strcasecmp(func->function_name.c_str(), "textcat") == 0) &&
		func->children.size() == 2)
	{
		auto expr_is_bpchar = [&](auto &&self, const Expression *e) -> bool {
			if (e == nullptr)
				return false;
			if (const auto *col_e = dynamic_cast<const BoundColumnRefExpression *>(e))
			{
				ColumnRef r{};
				const ColumnSchema *c = nullptr;
				return LookupBindingColumn(col_e->binding, cols, schema, r, c) && c != nullptr && c->type_oid == BPCHAROID;
			}
			if (const auto *fn_e = dynamic_cast<const BoundFunctionExpression *>(e))
			{
				if (fn_e->children.size() == 1 && IsTransparentCastFunctionName(fn_e->function_name))
					return self(self, fn_e->children[0].get());
				if (pg_strcasecmp(fn_e->function_name.c_str(), "coalesce") == 0 && !fn_e->children.empty())
					return self(self, fn_e->children[0].get());
			}
			return false;
		};
		uint8_t lhs_slot = 0, rhs_slot = 0;
		bool lhs_bpchar = false, rhs_bpchar = false;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, lhs_slot, &lhs_bpchar) ||
			!LowerStringOperand(func->children[1].get(), steps, &string_consts, next_slot, cols, schema, rhs_slot, &rhs_bpchar))
			return rollback();
		if (lhs_bpchar || expr_is_bpchar(expr_is_bpchar, func->children[0].get()))
		{
			if (next_slot >= kDataChunkMaxSlots)
				return rollback();
			const uint8_t trimmed = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_BTRIM, lhs_slot, 2, trimmed, static_cast<int64_t>(0xFFFFFFFFu)});
			lhs_slot = trimmed;
		}
		if (rhs_bpchar || expr_is_bpchar(expr_is_bpchar, func->children[1].get()))
		{
			if (next_slot >= kDataChunkMaxSlots)
				return rollback();
			const uint8_t trimmed = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_BTRIM, rhs_slot, 2, trimmed, static_cast<int64_t>(0xFFFFFFFFu)});
			rhs_slot = trimmed;
		}
		if (next_slot >= kDataChunkMaxSlots)
			return rollback();
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::STRING_CONCAT, lhs_slot, rhs_slot, out_slot, 0});
		return true;
	}

	if (pg_strcasecmp(func->function_name.c_str(), "coalesce") == 0 && func->children.size() >= 2)
	{
		Oid inferred_oid = InvalidOid;
		int32 inferred_typmod = -1;
		int8_t inferred_scale = 0;
		if (!InferProjectionExprSchema(func, cols, schema, inferred_oid, inferred_typmod, inferred_scale) ||
			!IsStringTypeOid(inferred_oid))
			return rollback();
		uint8_t acc_slot = 0;
		if (!LowerStringOperand(func->children[0].get(), steps, &string_consts, next_slot, cols, schema, acc_slot))
			return rollback();
		for (size_t i = 1; i < func->children.size(); ++i)
		{
			uint8_t next_arg = 0;
			if (!LowerStringOperand(func->children[i].get(), steps, &string_consts, next_slot, cols, schema, next_arg) ||
				next_slot >= kDataChunkMaxSlots)
				return rollback();
			const uint8_t dst = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::COALESCE_STRING, acc_slot, next_arg, dst, 0});
			acc_slot = dst;
		}
		out_slot = acc_slot;
		return true;
	}

	if (func->function_name == "case" && !func->children.empty())
	{
		Oid inferred_oid = InvalidOid;
		int32 inferred_typmod = -1;
		int8_t inferred_scale = 0;
		if (!InferProjectionExprSchema(func, cols, schema, inferred_oid, inferred_typmod, inferred_scale) ||
			!IsStringTypeOid(inferred_oid))
			return rollback();

		const Expression *base_expr = nullptr;
		size_t idx = 0;
		const auto *first_fn = dynamic_cast<const BoundFunctionExpression *>(func->children[0].get());
		if (first_fn == nullptr || first_fn->function_name != "when")
		{
			base_expr = func->children[0].get();
			idx = 1;
		}
		std::vector<const BoundFunctionExpression *> when_nodes;
		while (idx < func->children.size())
		{
			const auto *wf = dynamic_cast<const BoundFunctionExpression *>(func->children[idx].get());
			if (wf != nullptr && wf->function_name == "when" && wf->children.size() == 2)
			{
				when_nodes.push_back(wf);
				++idx;
			}
			else
				break;
		}
		if (when_nodes.empty() || idx + 1 < func->children.size())
			return rollback();
		const Expression *else_expr = (idx < func->children.size()) ? func->children[idx].get() : nullptr;

		/* Lower ELSE (or NULL string constant if omitted). */
		uint8_t cur_slot = 0;
		if (else_expr == nullptr)
		{
			if (next_slot >= kDataChunkMaxSlots)
				return rollback();
			cur_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_CONST, 1, 0, cur_slot, 0});
		}
		else if (!LowerStringOperand(else_expr, steps, &string_consts, next_slot, cols, schema, cur_slot))
			return rollback();

		/* Fold WHEN branches right-to-left: c1 ? t1 : (c2 ? t2 : else). */
		for (size_t i = when_nodes.size(); i-- > 0;)
		{
			uint8_t cond_slot = 0;
			if (base_expr != nullptr)
			{
				if (!LowerSimpleCaseEquality(base_expr, when_nodes[i]->children[0].get(), steps, &string_consts, next_slot, cols, schema, cond_slot))
					return rollback();
			}
			else
			{
				if (!LowerOptimizerBoolExpr(when_nodes[i]->children[0].get(), steps, &string_consts, next_slot, cols, schema, cond_slot))
					return rollback();
			}
			uint8_t then_slot = 0;
			if (!LowerStringOperand(when_nodes[i]->children[1].get(), steps, &string_consts, next_slot, cols, schema, then_slot) ||
				next_slot >= kDataChunkMaxSlots)
				return rollback();
			const uint8_t dst = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::STRING_CASE_ELSE_VAR, cond_slot, then_slot, dst, static_cast<int64_t>(cur_slot)});
			cur_slot = dst;
		}
		out_slot = cur_slot;
		return true;
	}

	return rollback();
}

static bool
ParseExtractFieldCode(const char *name, uint8_t &out_code)
{
	if (pg_strcasecmp(name, "year") == 0) { out_code = 0; return true; }
	if (pg_strcasecmp(name, "month") == 0) { out_code = 1; return true; }
	if (pg_strcasecmp(name, "day") == 0) { out_code = 2; return true; }
	if (pg_strcasecmp(name, "hour") == 0) { out_code = 3; return true; }
	if (pg_strcasecmp(name, "minute") == 0) { out_code = 4; return true; }
	if (pg_strcasecmp(name, "second") == 0) { out_code = 5; return true; }
	if (pg_strcasecmp(name, "dow") == 0) { out_code = 6; return true; }
	if (pg_strcasecmp(name, "doy") == 0) { out_code = 7; return true; }
	if (pg_strcasecmp(name, "epoch") == 0) { out_code = 8; return true; }
	return false;
}

static bool
ParseDateTruncUnitCode(const char *name, uint8_t &out_code)
{
	if (pg_strcasecmp(name, "second") == 0) { out_code = 0; return true; }
	if (pg_strcasecmp(name, "minute") == 0) { out_code = 1; return true; }
	if (pg_strcasecmp(name, "hour") == 0) { out_code = 2; return true; }
	if (pg_strcasecmp(name, "day") == 0) { out_code = 3; return true; }
	if (pg_strcasecmp(name, "month") == 0) { out_code = 4; return true; }
	if (pg_strcasecmp(name, "year") == 0) { out_code = 5; return true; }
	if (pg_strcasecmp(name, "week") == 0) { out_code = 6; return true; }
	return false;
}

bool
LowerExtractYearExpr(const BoundFunctionExpression *func,
					 std::vector<ProjectStep> &steps,
					 uint8_t &next_slot,
					 const std::vector<ColumnRef> &cols,
					 const std::vector<ColumnSchema> &schema,
					 int8_t &out_scale,
					 uint8_t &out_slot)
{
	if (func == nullptr || func->children.size() != 2 || next_slot >= kDataChunkMaxSlots)
		return false;
	if (pg_strcasecmp(func->function_name.c_str(), "date_trunc") == 0)
	{
		const auto *field = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[0].get()));
		uint8_t unit_code = 0;
		if (field == nullptr || field->is_null || !ParseDateTruncUnitCode(field->value.c_str(), unit_code))
			return false;
		const auto *value = UnwrapTransparentCastColumn(func->children[1].get());
		uint8_t ts_slot = 0;
		if (value != nullptr)
		{
			ColumnRef ref{};
			const ColumnSchema *col = nullptr;
			if (!LookupBindingColumn(value->binding, cols, schema, ref, col) ||
				col == nullptr || col->type_oid != TIMESTAMPOID || col->decode_kind != ColumnDecodeKind::INT64_INT8)
				return false;
			ts_slot = col->chunk_slot;
		}
		else
		{
			Oid arg_oid = InvalidOid;
			int32 arg_typmod = -1;
			int8_t arg_scale = 0;
			if (!InferProjectionExprSchema(func->children[1].get(), cols, schema, arg_oid, arg_typmod, arg_scale) ||
				arg_oid != TIMESTAMPOID)
				return false;
			if (!LowerOptimizerExpr(func->children[1].get(), steps, next_slot, cols, schema, nullptr, arg_scale, ts_slot, true) ||
				next_slot >= kDataChunkMaxSlots)
				return false;
		}
		out_slot = next_slot++;
		out_scale = 0;
		steps.push_back(ProjectStep{ProjectOp::DATE_TRUNC_TIMESTAMP, ts_slot, unit_code, out_slot, 0});
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "extract") != 0 &&
		pg_strcasecmp(func->function_name.c_str(), "date_part") != 0)
		return false;
	const auto *field = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[0].get()));
	uint8_t field_code = 0;
	if (field == nullptr || field->is_null || !ParseExtractFieldCode(field->value.c_str(), field_code))
		return false;
	const auto *value = UnwrapTransparentCastColumn(func->children[1].get());
	if (value != nullptr)
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(value->binding, cols, schema, ref, col) || col == nullptr)
			return false;
		if (col->decode_kind == ColumnDecodeKind::INT32_DATE ||
			(col->type_oid == DATEOID && col->decode_kind == ColumnDecodeKind::INT64_INT8))
		{
			if (field_code == 3 || field_code == 4 || field_code == 5)
				return false;
			out_slot = next_slot++;
			out_scale = 0;
			const int64_t from_int64 = (col->decode_kind == ColumnDecodeKind::INT64_INT8) ? 1 : 0;
			steps.push_back(ProjectStep{ProjectOp::EXTRACT_FIELD_FROM_DATE, col->chunk_slot, field_code, out_slot, from_int64});
			return true;
		}
		if (col->type_oid == TIMESTAMPOID && col->decode_kind == ColumnDecodeKind::INT64_INT8)
		{
			out_slot = next_slot++;
			out_scale = 0;
			steps.push_back(ProjectStep{ProjectOp::EXTRACT_FIELD_FROM_TIMESTAMP, col->chunk_slot, field_code, out_slot, 0});
			return true;
		}
		return false;
	}
	/* Allow EXTRACT on a timestamp-producing expression (e.g. DATE_TRUNC). */
	Oid arg_oid = InvalidOid;
	int32 arg_typmod = -1;
	int8_t arg_scale = 0;
	uint8_t ts_slot = 0;
	if (InferProjectionExprSchema(func->children[1].get(), cols, schema, arg_oid, arg_typmod, arg_scale) &&
		arg_oid == TIMESTAMPOID &&
		LowerOptimizerExpr(func->children[1].get(), steps, next_slot, cols, schema, nullptr, arg_scale, ts_slot, true) &&
		next_slot < kDataChunkMaxSlots)
	{
		out_slot = next_slot++;
		out_scale = 0;
		steps.push_back(ProjectStep{ProjectOp::EXTRACT_FIELD_FROM_TIMESTAMP, ts_slot, field_code, out_slot, 0});
		return true;
	}
	return false;
}

static bool
LowerStringLengthExpr(const BoundFunctionExpression *func,
					  std::vector<ProjectStep> &steps,
					  std::vector<char> *string_consts,
					  uint8_t &next_slot,
					  const std::vector<ColumnRef> &cols,
					  const std::vector<ColumnSchema> &schema,
					  int8_t &out_scale,
					  uint8_t &out_slot)
{
	if (func == nullptr || func->children.size() != 1 || next_slot >= kDataChunkMaxSlots)
		return false;
	if (pg_strcasecmp(func->function_name.c_str(), "length") != 0 &&
		pg_strcasecmp(func->function_name.c_str(), "char_length") != 0 &&
		pg_strcasecmp(func->function_name.c_str(), "character_length") != 0)
		return false;
	uint8_t str_slot = 0;
	if (!LowerStringOperand(func->children[0].get(), steps, string_consts, next_slot, cols, schema, str_slot) ||
		next_slot >= kDataChunkMaxSlots)
		return false;
	out_slot = next_slot++;
	out_scale = 0;
	steps.push_back(ProjectStep{ProjectOp::STRING_LENGTH, str_slot, 0, out_slot, 0});
	return true;
}

static bool
LowerNumericScalarFunc(const BoundFunctionExpression *func,
					   std::vector<ProjectStep> &steps,
					   uint8_t &next_slot,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   const std::vector<MaterializedOptExpr> *cache,
					   int8_t &out_scale,
					   uint8_t &out_slot,
					   std::vector<char> *string_consts)
{
	if (func == nullptr)
		return false;
	if (pg_strcasecmp(func->function_name.c_str(), "round") == 0 &&
		(func->children.size() == 1 || func->children.size() == 2))
	{
		int64_t target_digits = 0;
		if (func->children.size() == 2)
		{
			const auto *digits_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
			if (!TryParseInt64Const(digits_const, target_digits) || target_digits < -18 || target_digits > 18)
				return false;
		}
		int8_t in_scale = 0;
		uint8_t in_slot = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, in_scale, in_slot, true, string_consts) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		out_scale = static_cast<int8_t>(target_digits > 0 ? target_digits : 0);
		steps.push_back(ProjectStep{ProjectOp::NUMERIC_ROUND, in_slot, static_cast<uint8_t>(in_scale), out_slot, target_digits});
		return true;
	}
	if ((pg_strcasecmp(func->function_name.c_str(), "floor") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "ceil") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "ceiling") == 0) &&
		func->children.size() == 1)
	{
		int8_t in_scale = 0;
		uint8_t in_slot = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, in_scale, in_slot, true, string_consts) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		const bool is_floor = (pg_strcasecmp(func->function_name.c_str(), "floor") == 0);
		out_slot = next_slot++;
		out_scale = 0;
		steps.push_back(ProjectStep{is_floor ? ProjectOp::NUMERIC_FLOOR : ProjectOp::NUMERIC_CEIL,
			in_slot, static_cast<uint8_t>(in_scale), out_slot, 0});
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "abs") == 0 && func->children.size() == 1)
	{
		int8_t in_scale = 0;
		uint8_t in_slot = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, in_scale, in_slot, true, string_consts) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		out_scale = in_scale;
		steps.push_back(ProjectStep{ProjectOp::NUMERIC_ABS, in_slot, 0, out_slot, 0});
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "coalesce") == 0 && func->children.size() >= 2)
	{
		std::vector<uint8_t> arg_slots;
		std::vector<int8_t> arg_scales;
		int8_t max_scale = 0;
		for (const auto &ch : func->children)
		{
			int8_t sc = 0;
			uint8_t sl = 0;
			if (!LowerOptimizerExpr(ch.get(), steps, next_slot, cols, schema, cache, sc, sl, true, string_consts))
				return false;
			arg_slots.push_back(sl);
			arg_scales.push_back(sc);
			if (sc > max_scale)
				max_scale = sc;
		}
		uint8_t acc_slot = arg_slots[0];
		if (!AppendScaleProjectStep(acc_slot, arg_scales[0], max_scale, steps, next_slot, acc_slot))
			return false;
		for (size_t i = 1; i < arg_slots.size(); ++i)
		{
			uint8_t rhs_slot = arg_slots[i];
			if (!AppendScaleProjectStep(rhs_slot, arg_scales[i], max_scale, steps, next_slot, rhs_slot) ||
				next_slot >= kDataChunkMaxSlots)
				return false;
			const uint8_t dst = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::COALESCE_INT64, acc_slot, rhs_slot, dst, 0});
			acc_slot = dst;
		}
		out_slot = acc_slot;
		out_scale = max_scale;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "nullif") == 0 && func->children.size() == 2)
	{
		int8_t ls = 0, rs = 0;
		uint8_t lsl = 0, rsl = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, ls, lsl, true, string_consts) ||
			!LowerOptimizerExpr(func->children[1].get(), steps, next_slot, cols, schema, cache, rs, rsl, true, string_consts))
			return false;
		const int8_t max_scale = static_cast<int8_t>(Max(ls, rs));
		uint8_t la = lsl, ra = rsl;
		if (!AppendScaleProjectStep(lsl, ls, max_scale, steps, next_slot, la) ||
			!AppendScaleProjectStep(rsl, rs, max_scale, steps, next_slot, ra) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		out_scale = max_scale;
		steps.push_back(ProjectStep{ProjectOp::NULLIF_INT64, la, ra, out_slot, 0});
		return true;
	}
	return false;
}

bool
LowerNumericBinaryExpr(const BoundFunctionExpression *func,
					   std::vector<ProjectStep> &steps,
					   uint8_t &next_slot,
					   const std::vector<ColumnRef> &cols,
					   const std::vector<ColumnSchema> &schema,
					   const std::vector<MaterializedOptExpr> *cache,
					   int8_t &out_scale,
					   uint8_t &out_slot,
					   std::vector<char> *string_consts)
{
	if (func == nullptr || func->children.size() != 2)
		return false;
	const bool is_mul = func->function_name == "*";
	const bool is_add = func->function_name == "+";
	const bool is_sub = func->function_name == "-";
	const bool is_div = func->function_name == "/";
	const bool is_mod = func->function_name == "%";
	if (!is_mul && !is_add && !is_sub && !is_div && !is_mod)
		return false;

	const Expression *lhs = func->children[0].get();
	const Expression *rhs = func->children[1].get();
	const auto *lhs_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(lhs));
	const auto *rhs_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(rhs));

	if (is_mod)
	{
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		int8_t lhs_scale = 0;
		int8_t rhs_scale = 0;
		uint8_t lhs_slot = 0;
		uint8_t rhs_slot = 0;
		if (!LowerOptimizerExpr(lhs, steps, next_slot, cols, schema, cache, lhs_scale, lhs_slot, true, string_consts) ||
			!LowerOptimizerExpr(rhs, steps, next_slot, cols, schema, cache, rhs_scale, rhs_slot, true, string_consts))
			return false;
		out_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
		uint8_t lhs_aligned = lhs_slot;
		uint8_t rhs_aligned = rhs_slot;
		if (!AppendScaleProjectStep(lhs_slot, lhs_scale, out_scale, steps, next_slot, lhs_aligned) ||
			!AppendScaleProjectStep(rhs_slot, rhs_scale, out_scale, steps, next_slot, rhs_aligned) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::NUMERIC_MOD_VAR_VAR, lhs_aligned, rhs_aligned, out_slot, 0});
		return true;
	}

	if (is_div)
	{
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		int8_t lhs_scale = 0;
		int8_t rhs_scale = 0;
		uint8_t lhs_slot = 0;
		uint8_t rhs_slot = 0;
		if (!LowerOptimizerExpr(lhs, steps, next_slot, cols, schema, cache, lhs_scale, lhs_slot, true, string_consts) ||
			!LowerOptimizerExpr(rhs, steps, next_slot, cols, schema, cache, rhs_scale, rhs_slot, true, string_consts))
			return false;
		const Oid op_rettype = OidIsValid(func->op_oid) ? get_op_rettype(func->op_oid) : InvalidOid;
		if ((op_rettype == INT2OID || op_rettype == INT4OID || op_rettype == INT8OID) &&
			lhs_scale == 0 && rhs_scale == 0)
		{
			if (next_slot >= kDataChunkMaxSlots)
				return false;
			out_scale = 0;
			out_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::NUMERIC_DIV_VAR_VAR, lhs_slot, rhs_slot, out_slot, 1});
			return true;
		}
		int64_t factor = 0;
		int desired_scale = (lhs_const != nullptr || rhs_const != nullptr)
			? static_cast<int>(std::max<int8_t>(kProjectionConstDivisionScale, std::max(lhs_scale, rhs_scale)))
			: static_cast<int>(kProjectionDivisionScale);
		const int max_scale = 18 + static_cast<int>(lhs_scale) - static_cast<int>(rhs_scale);
		if (desired_scale > max_scale)
			desired_scale = max_scale;
		if (desired_scale < 0)
			return false;
		out_scale = static_cast<int8_t>(desired_scale);
		if (!Pow10Int64(static_cast<int>(out_scale) + static_cast<int>(rhs_scale) - static_cast<int>(lhs_scale), factor) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::NUMERIC_DIV_VAR_VAR, lhs_slot, rhs_slot, out_slot, factor});
		return true;
	}

	if (is_mul)
	{
		if (lhs_const != nullptr && rhs_const != nullptr)
			return false;
		if (lhs_const != nullptr || rhs_const != nullptr)
		{
			const Expression *var_expr = lhs_const != nullptr ? rhs : lhs;
			const auto *const_expr = lhs_const != nullptr ? lhs_const : rhs_const;
			int8_t var_scale = 0;
			uint8_t var_slot = 0;
			if (!LowerOptimizerExpr(var_expr, steps, next_slot, cols, schema, cache, var_scale, var_slot, true, string_consts))
				return false;
			int8_t const_scale = 0;
			int64_t const_value = 0;
			if (!ScaleNumericConstantToInt64(const_expr, const_scale, const_value) || next_slot >= kDataChunkMaxSlots)
				return false;
			out_slot = next_slot++;
			out_scale = static_cast<int8_t>(var_scale + const_scale);
			steps.push_back(ProjectStep{ProjectOp::NUMERIC_MUL_VAR_CONST, var_slot, 0, out_slot, const_value});
			return true;
		}
		int8_t lhs_scale = 0;
		int8_t rhs_scale = 0;
		uint8_t lhs_slot = 0;
		uint8_t rhs_slot = 0;
		if (!LowerOptimizerExpr(lhs, steps, next_slot, cols, schema, cache, lhs_scale, lhs_slot, true, string_consts) ||
			!LowerOptimizerExpr(rhs, steps, next_slot, cols, schema, cache, rhs_scale, rhs_slot, true, string_consts) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		out_scale = static_cast<int8_t>(lhs_scale + rhs_scale);
		steps.push_back(ProjectStep{ProjectOp::NUMERIC_MUL_VAR_VAR, lhs_slot, rhs_slot, out_slot, 0});
		return true;
	}

	if (lhs_const != nullptr && rhs_const != nullptr)
		return false;
	if (lhs_const != nullptr)
	{
		int8_t rhs_scale = 0;
		uint8_t rhs_slot = 0;
		if (!LowerOptimizerExpr(rhs, steps, next_slot, cols, schema, cache, rhs_scale, rhs_slot, true, string_consts))
			return false;
		int8_t lhs_scale = 0;
		int64_t lhs_value = 0;
		if (!ScaleNumericConstantToInt64(lhs_const, lhs_scale, lhs_value))
			return false;
		out_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
		uint8_t rhs_aligned = rhs_slot;
		if (!AppendScaleProjectStep(rhs_slot, rhs_scale, out_scale, steps, next_slot, rhs_aligned) ||
			!RescaleInt64Constant(lhs_value, lhs_scale, out_scale, lhs_value) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{
			is_sub ? ProjectOp::NUMERIC_SUB_CONST_VAR : ProjectOp::NUMERIC_ADD_CONST_VAR,
			0,
			rhs_aligned,
			out_slot,
			lhs_value});
		return true;
	}
	if (rhs_const != nullptr)
	{
		int8_t lhs_scale = 0;
		uint8_t lhs_slot = 0;
		if (!LowerOptimizerExpr(lhs, steps, next_slot, cols, schema, cache, lhs_scale, lhs_slot, true, string_consts))
			return false;
		int8_t rhs_scale = 0;
		int64_t rhs_value = 0;
		if (!ScaleNumericConstantToInt64(rhs_const, rhs_scale, rhs_value))
			return false;
		out_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
		uint8_t lhs_aligned = lhs_slot;
		if (!AppendScaleProjectStep(lhs_slot, lhs_scale, out_scale, steps, next_slot, lhs_aligned) ||
			!RescaleInt64Constant(rhs_value, rhs_scale, out_scale, rhs_value) ||
			next_slot >= kDataChunkMaxSlots)
			return false;
		out_slot = next_slot++;
		steps.push_back(ProjectStep{
			is_sub ? ProjectOp::NUMERIC_SUB_VAR_CONST : ProjectOp::NUMERIC_ADD_VAR_CONST,
			lhs_aligned,
			0,
			out_slot,
			rhs_value});
		return true;
	}
	int8_t lhs_scale = 0;
	int8_t rhs_scale = 0;
	uint8_t lhs_slot = 0;
	uint8_t rhs_slot = 0;
	if (!LowerOptimizerExpr(lhs, steps, next_slot, cols, schema, cache, lhs_scale, lhs_slot, true, string_consts) ||
		!LowerOptimizerExpr(rhs, steps, next_slot, cols, schema, cache, rhs_scale, rhs_slot, true, string_consts))
		return false;
	out_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
	uint8_t lhs_aligned = lhs_slot;
	uint8_t rhs_aligned = rhs_slot;
	if (!AppendScaleProjectStep(lhs_slot, lhs_scale, out_scale, steps, next_slot, lhs_aligned) ||
		!AppendScaleProjectStep(rhs_slot, rhs_scale, out_scale, steps, next_slot, rhs_aligned) ||
		next_slot >= kDataChunkMaxSlots)
		return false;
	out_slot = next_slot++;
	steps.push_back(ProjectStep{
		is_sub ? ProjectOp::NUMERIC_SUB_VAR_VAR : ProjectOp::NUMERIC_ADD_VAR_VAR,
		lhs_aligned,
		rhs_aligned,
		out_slot,
		0});
	return true;
}

bool
LowerCaseExpr(const BoundFunctionExpression *func,
			  std::vector<ProjectStep> &steps,
			  uint8_t &next_slot,
			  const std::vector<ColumnRef> &cols,
			  const std::vector<ColumnSchema> &schema,
			  const std::vector<MaterializedOptExpr> *cache,
			  int8_t &out_scale,
			  uint8_t &out_slot,
			  std::vector<char> *string_consts)
{
	if (func == nullptr || func->function_name != "case" || func->children.empty())
		return false;

	const Expression *base_expr = nullptr;
	size_t idx = 0;
	const auto *first_fn = dynamic_cast<const BoundFunctionExpression *>(func->children[0].get());
	if (first_fn == nullptr || first_fn->function_name != "when")
	{
		base_expr = func->children[0].get();
		idx = 1;
	}
	std::vector<const BoundFunctionExpression *> when_nodes;
	while (idx < func->children.size())
	{
		const auto *wf = dynamic_cast<const BoundFunctionExpression *>(func->children[idx].get());
		if (wf != nullptr && wf->function_name == "when" && wf->children.size() == 2)
		{
			when_nodes.push_back(wf);
			++idx;
		}
		else
			break;
	}
	if (when_nodes.empty() || idx + 1 < func->children.size())
	{
		if (pg_yaap_trace_hooks)
			elog(LOG, "pg_yaap: LowerCaseExpr shape rejected n_children=%zu when_nodes=%zu idx=%zu",
				 func->children.size(), when_nodes.size(), idx);
		return false;
	}
	const Expression *else_expr = (idx < func->children.size()) ? func->children[idx].get() : nullptr;

	/* Fast path: single searched WHEN + constant ELSE. */
	if (base_expr == nullptr && when_nodes.size() == 1 && else_expr != nullptr)
	{
		const auto *else_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(else_expr));
		if (else_const != nullptr && !else_const->is_null)
		{
			uint8_t cond_slot = 0;
			if (!LowerOptimizerBoolExpr(when_nodes[0]->children[0].get(), steps, string_consts, next_slot, cols, schema, cond_slot))
			{
				if (pg_yaap_trace_hooks)
				{
					const Expression *ce = when_nodes[0]->children[0].get();
					elog(LOG, "pg_yaap: LowerCaseExpr fast-path cond failed type=%d", ce != nullptr ? static_cast<int>(ce->type) : -1);
					if (const auto *cr = dynamic_cast<const BoundColumnRefExpression *>(ce))
					{
						ColumnRef dbg_ref{};
						const ColumnSchema *dbg_col = nullptr;
						const bool found = LookupBindingColumn(cr->binding, cols, schema, dbg_ref, dbg_col);
						elog(LOG, "pg_yaap: LowerCaseExpr cond col binding=(%zu,%zu) found=%d oid=%u decode=%d",
							 cr->binding.table_index.index, cr->binding.column_index.index,
							 found ? 1 : 0,
							 dbg_col != nullptr ? dbg_col->type_oid : 0u,
							 dbg_col != nullptr ? static_cast<int>(dbg_col->decode_kind) : -1);
					}
					else if (const auto *cf = dynamic_cast<const BoundFunctionExpression *>(ce))
						elog(LOG, "pg_yaap: LowerCaseExpr cond fn=%s children=%zu", cf->function_name.c_str(), cf->children.size());
				}
				return false;
			}
			int8_t then_scale = 0;
			uint8_t then_slot = 0;
			if (!LowerOptimizerExpr(when_nodes[0]->children[1].get(), steps, next_slot, cols, schema, cache, then_scale, then_slot, true, string_consts))
				return false;
			int64_t else_value = 0;
			if (ScaleConstantToTargetScale(else_const, then_scale, else_value) && next_slot < kDataChunkMaxSlots)
			{
				out_slot = next_slot++;
				out_scale = then_scale;
				steps.push_back(ProjectStep{ProjectOp::NUMERIC_CASE_VAR_CONST, cond_slot, then_slot, out_slot, else_value});
				return true;
			}
		}
	}

	/* General multi-branch CASE: lower conditions, THEN values, ELSE, align scales, fold right-to-left. */
	Oid case_oid = InvalidOid;
	int32 case_typmod = -1;
	int8_t case_inferred_scale = 0;
	const bool is_string_case =
		InferProjectionExprSchema(func, cols, schema, case_oid, case_typmod, case_inferred_scale) &&
		(case_oid == TEXTOID || case_oid == VARCHAROID || case_oid == BPCHAROID);

	std::vector<uint8_t> cond_slots(when_nodes.size());
	std::vector<uint8_t> then_slots(when_nodes.size());
	std::vector<int8_t> then_scales(when_nodes.size());
	int8_t max_scale = 0;

	for (size_t i = 0; i < when_nodes.size(); ++i)
	{
		if (base_expr != nullptr)
		{
			if (!LowerSimpleCaseEquality(base_expr, when_nodes[i]->children[0].get(), steps, string_consts, next_slot, cols, schema, cond_slots[i]))
				return false;
		}
		else
		{
			if (!LowerOptimizerBoolExpr(when_nodes[i]->children[0].get(), steps, string_consts, next_slot, cols, schema, cond_slots[i]))
				return false;
		}
		if (!LowerOptimizerExpr(when_nodes[i]->children[1].get(), steps, next_slot, cols, schema, cache, then_scales[i], then_slots[i], !is_string_case, string_consts))
			return false;
		if (!is_string_case && then_scales[i] > max_scale)
			max_scale = then_scales[i];
	}

	uint8_t cur_slot = 0;
	int8_t else_scale = 0;
	if (else_expr == nullptr)
	{
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		cur_slot = next_slot++;
		steps.push_back(ProjectStep{ProjectOp::CONST_NULL_INT64, 0, 0, cur_slot, 0});
	}
	else
	{
		if (!LowerOptimizerExpr(else_expr, steps, next_slot, cols, schema, cache, else_scale, cur_slot, !is_string_case, string_consts))
			return false;
		if (!is_string_case && else_scale > max_scale)
			max_scale = else_scale;
	}

	if (!is_string_case && else_expr != nullptr && !AppendScaleProjectStep(cur_slot, else_scale, max_scale, steps, next_slot, cur_slot))
		return false;

	for (size_t i = when_nodes.size(); i-- > 0;)
	{
		uint8_t aligned_then = then_slots[i];
		if (!is_string_case && !AppendScaleProjectStep(then_slots[i], then_scales[i], max_scale, steps, next_slot, aligned_then))
			return false;
		if (next_slot >= kDataChunkMaxSlots)
			return false;
		const uint8_t dst = next_slot++;
		steps.push_back(ProjectStep{
			is_string_case ? ProjectOp::STRING_CASE_ELSE_VAR : ProjectOp::NUMERIC_CASE_ELSE_VAR,
			cond_slots[i], aligned_then, dst, cur_slot});
		cur_slot = dst;
	}
	out_scale = is_string_case ? 0 : max_scale;
	out_slot = cur_slot;
	return true;
}

bool
LowerOptimizerExpr(const Expression *expr,
				   std::vector<ProjectStep> &steps,
				   uint8_t &next_slot,
				   const std::vector<ColumnRef> &cols,
				   const std::vector<ColumnSchema> &schema,
				   const std::vector<MaterializedOptExpr> *cache,
				   int8_t &out_scale,
				   uint8_t &out_slot,
				   bool require_int64_slot,
				   std::vector<char> *string_consts)
{
	if (expr == nullptr)
		return false;
	if (LookupCachedOptimizerExpr(expr, cache, out_scale, out_slot))
		return true;
	if (expr->type == ExpressionType::BOUND_CONSTANT)
		return LowerProjectionConstant(static_cast<const BoundConstantExpression *>(expr), steps, next_slot, out_scale, out_slot);
	if (expr->type == ExpressionType::BOUND_COLUMN_REF)
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		const auto *bound = static_cast<const BoundColumnRefExpression *>(expr);
		if (!LookupBindingColumn(bound->binding, cols, schema, ref, col) || col == nullptr || !ColumnNumericScale(*col, out_scale))
			return false;
		if (require_int64_slot &&
			(col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			 col->decode_kind == ColumnDecodeKind::INT32_DATE))
		{
			for (const ProjectStep &existing : steps)
			{
				if (existing.op == ProjectOp::INT32_TO_INT64_VAR && existing.in_a_chunk_slot == col->chunk_slot)
				{
					out_slot = existing.out_chunk_slot;
					return true;
				}
			}
			if (next_slot >= kDataChunkMaxSlots)
				return false;
			out_slot = next_slot++;
			steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, col->chunk_slot, 0, out_slot, 0});
			return true;
		}
		out_slot = col->chunk_slot;
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		out_scale = 0;
		return LowerOptimizerBoolExpr(expr, steps, string_consts, next_slot, cols, schema, out_slot);
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *func = static_cast<const BoundFunctionExpression *>(expr);
	if (func->children.size() == 1 && IsTransparentCastFunctionName(func->function_name))
	{
		const bool is_int_cast =
			func->function_name == "int2" || func->function_name == "int4" || func->function_name == "int8";
		const bool cast_to_int64 = require_int64_slot || is_int_cast ||
			func->function_name == "numeric" ||
			func->function_name == "float8" || func->function_name == "float4";
		int8_t child_scale = 0;
		uint8_t child_slot = 0;
		if (!LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, child_scale, child_slot, cast_to_int64, string_consts))
			return false;
		if (is_int_cast && child_scale > 0)
		{
			if (!AppendScaleProjectStep(child_slot, child_scale, 0, steps, next_slot, out_slot))
				return false;
			out_scale = 0;
			return true;
		}
		out_scale = child_scale;
		out_slot = child_slot;
		return true;
	}
	if (func->function_name == "numeric" && func->children.size() == 2)
	{
		int64_t typmod_val = -1;
		const auto *tm_const = dynamic_cast<const BoundConstantExpression *>(func->children[1].get());
		if (tm_const != nullptr && !tm_const->is_null && TryParseInt64Const(tm_const, typmod_val))
		{
			int8_t child_scale = 0;
			uint8_t child_slot = 0;
			if (LowerOptimizerExpr(func->children[0].get(), steps, next_slot, cols, schema, cache, child_scale, child_slot, true, string_consts))
			{
				const int32 tm = static_cast<int32>(typmod_val);
				const int8_t target_scale = (tm >= VARHDRSZ)
					? static_cast<int8_t>(ExtractNumericTypmodScale(tm))
					: child_scale;
				if (AppendScaleProjectStep(child_slot, child_scale, target_scale, steps, next_slot, out_slot))
				{
					out_scale = target_scale;
					return true;
				}
			}
		}
		return false;
	}
	if (LowerExtractYearExpr(func, steps, next_slot, cols, schema, out_scale, out_slot) ||
		LowerStringLengthExpr(func, steps, string_consts, next_slot, cols, schema, out_scale, out_slot) ||
		LowerNumericScalarFunc(func, steps, next_slot, cols, schema, cache, out_scale, out_slot, string_consts) ||
		LowerCaseExpr(func, steps, next_slot, cols, schema, cache, out_scale, out_slot, string_consts) ||
		LowerNumericBinaryExpr(func, steps, next_slot, cols, schema, cache, out_scale, out_slot, string_consts))
		return true;
	if (LowerOptimizerBoolExpr(func, steps, string_consts, next_slot, cols, schema, out_slot))
	{
		out_scale = 0;
		return true;
	}
	return false;
}

bool
InferProjectionExprSchema(const Expression *expr,
						  const std::vector<ColumnRef> &cols,
						  const std::vector<ColumnSchema> &schema,
						  Oid &out_type_oid,
						  int32 &out_typmod,
						  int8_t &out_scale)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_COLUMN_REF)
	{
		ColumnRef ref{};
		const ColumnSchema *col = nullptr;
		if (!LookupBindingColumn(static_cast<const BoundColumnRefExpression *>(expr)->binding, cols, schema, ref, col) || col == nullptr)
			return false;
		out_type_oid = col->type_oid;
		out_typmod = col->typmod;
		return ColumnNumericScale(*col, out_scale);
	}
	if (expr->type == ExpressionType::BOUND_CONSTANT)
	{
		const auto *constant = static_cast<const BoundConstantExpression *>(expr);
		if (constant->is_null)
		{
			out_type_oid = (constant->type_oid != InvalidOid) ? static_cast<Oid>(constant->type_oid) : INT8OID;
			out_typmod = constant->typmod;
			out_scale = 0;
			return true;
		}
		if (pg_strcasecmp(constant->value.c_str(), "true") == 0 || pg_strcasecmp(constant->value.c_str(), "false") == 0)
		{
			out_type_oid = BOOLOID;
			out_typmod = -1;
			out_scale = 0;
			return true;
		}
		if (constant->value.empty())
		{
			out_type_oid = TEXTOID;
			out_typmod = -1;
			out_scale = 0;
			return true;
		}
		{
			const char *p = constant->value.c_str();
			char *end = nullptr;
			errno = 0;
			(void) std::strtoll(p, &end, 10);
			if (errno == 0 && end != p && *end == '\0')
			{
				out_type_oid = INT8OID;
				out_typmod = -1;
				out_scale = 0;
				return true;
			}
		}
		if (constant->value.find('.') != std::string::npos)
		{
			int8_t num_scale = 0;
			int64_t num_val = 0;
			if (ScaleNumericConstantToInt64(constant, num_scale, num_val))
			{
				out_type_oid = NUMERICOID;
				out_typmod = -1;
				out_scale = num_scale;
				return true;
			}
		}
		out_type_oid = TEXTOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		out_type_oid = BOOLOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
		return false;
	const auto *func = static_cast<const BoundFunctionExpression *>(expr);
	if (func->children.size() == 1 && IsTransparentCastFunctionName(func->function_name))
		return InferProjectionExprSchema(func->children[0].get(), cols, schema, out_type_oid, out_typmod, out_scale);
	if (func->function_name == "numeric" && func->children.size() == 2)
	{
		Oid inner_oid = InvalidOid;
		int32 inner_typmod = -1;
		int8_t inner_scale = 0;
		int64_t typmod_val = -1;
		const auto *tm_const = dynamic_cast<const BoundConstantExpression *>(func->children[1].get());
		if (tm_const != nullptr && !tm_const->is_null && TryParseInt64Const(tm_const, typmod_val) &&
			InferProjectionExprSchema(func->children[0].get(), cols, schema, inner_oid, inner_typmod, inner_scale))
		{
			out_type_oid = NUMERICOID;
			out_typmod = static_cast<int32>(typmod_val);
			out_scale = (out_typmod >= VARHDRSZ)
				? static_cast<int8_t>(ExtractNumericTypmodScale(out_typmod))
				: inner_scale;
			return true;
		}
		return false;
	}
	if (func->function_name == "case")
	{
		if (func->children.empty())
			return false;
		size_t idx = 0;
		const auto *first_fn = dynamic_cast<const BoundFunctionExpression *>(func->children[0].get());
		if (first_fn == nullptr || first_fn->function_name != "when")
			idx = 1;
		std::vector<const Expression *> branch_exprs;
		while (idx < func->children.size())
		{
			const auto *wf = dynamic_cast<const BoundFunctionExpression *>(func->children[idx].get());
			if (wf != nullptr && wf->function_name == "when" && wf->children.size() == 2)
			{
				branch_exprs.push_back(wf->children[1].get());
				++idx;
			}
			else
				break;
		}
		if (branch_exprs.empty() || idx + 1 < func->children.size())
			return false;
		if (idx < func->children.size())
			branch_exprs.push_back(func->children[idx].get());

		bool saw_str = false;
		bool saw_numeric = false;
		bool saw_integral = false;
		Oid common_oid = InvalidOid;
		int32 common_typmod = -1;
		int8_t max_scale = 0;
		for (const Expression *br : branch_exprs)
		{
			if (const auto *c = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(br)))
			{
				if (c->is_null)
					continue;
			}
			Oid bt = InvalidOid;
			int32 btm = -1;
			int8_t bsc = 0;
			if (!InferProjectionExprSchema(br, cols, schema, bt, btm, bsc))
				return false;
			if (IsStringTypeOid(bt))
				saw_str = true;
			else if (bt == NUMERICOID || bt == FLOAT8OID || bt == FLOAT4OID)
				saw_numeric = true;
			else if (bt == BOOLOID || bt == INT2OID || bt == INT4OID || bt == INT8OID)
				saw_integral = true;
			if (common_oid == InvalidOid)
			{
				common_oid = bt;
				common_typmod = btm;
			}
			if (bsc > max_scale)
				max_scale = bsc;
		}
		if (saw_str)
		{
			out_type_oid = TEXTOID;
			out_typmod = -1;
			out_scale = 0;
			return true;
		}
		if (saw_numeric)
		{
			out_type_oid = NUMERICOID;
			out_typmod = -1;
			out_scale = max_scale;
			return true;
		}
		if (saw_integral)
		{
			out_type_oid = INT8OID;
			out_typmod = -1;
			out_scale = 0;
			return true;
		}
		if (common_oid != InvalidOid)
		{
			out_type_oid = common_oid;
			out_typmod = common_typmod;
			out_scale = max_scale;
			return true;
		}
		out_type_oid = INT8OID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "extract") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "date_part") == 0)
	{
		out_type_oid = NUMERICOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "date_trunc") == 0)
	{
		out_type_oid = TIMESTAMPOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "length") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "char_length") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "character_length") == 0)
	{
		out_type_oid = INT4OID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "round") == 0 &&
		(func->children.size() == 1 || func->children.size() == 2))
	{
		int64_t target_digits = 0;
		if (func->children.size() == 2)
		{
			const auto *digits_const = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get()));
			if (!TryParseInt64Const(digits_const, target_digits))
				return false;
		}
		out_type_oid = NUMERICOID;
		out_scale = static_cast<int8_t>(target_digits > 0 ? target_digits : 0);
		out_typmod = MakeNumericTypmod(18, out_scale);
		return true;
	}
	if ((pg_strcasecmp(func->function_name.c_str(), "floor") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "ceil") == 0 ||
		 pg_strcasecmp(func->function_name.c_str(), "ceiling") == 0) &&
		func->children.size() == 1)
	{
		out_type_oid = INT8OID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "abs") == 0 && func->children.size() == 1)
	{
		return InferProjectionExprSchema(func->children[0].get(), cols, schema, out_type_oid, out_typmod, out_scale);
	}
	if ((pg_strcasecmp(func->function_name.c_str(), "coalesce") == 0 && func->children.size() >= 2) ||
		(pg_strcasecmp(func->function_name.c_str(), "nullif") == 0 && func->children.size() == 2))
	{
		bool saw_str = false;
		bool saw_numeric = false;
		int8_t max_scale = 0;
		Oid first_oid = InvalidOid;
		int32 first_typmod = -1;
		for (const auto &ch : func->children)
		{
			if (const auto *c = dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(ch.get())))
				if (c->is_null)
					continue;
			Oid bt = InvalidOid;
			int32 btm = -1;
			int8_t bsc = 0;
			if (!InferProjectionExprSchema(ch.get(), cols, schema, bt, btm, bsc))
				return false;
			if (IsStringTypeOid(bt)) saw_str = true;
			else if (bt == NUMERICOID) saw_numeric = true;
			if (first_oid == InvalidOid) { first_oid = bt; first_typmod = btm; }
			if (bsc > max_scale) max_scale = bsc;
		}
		if (saw_str) { out_type_oid = TEXTOID; out_typmod = -1; out_scale = 0; return true; }
		if (saw_numeric) { out_type_oid = NUMERICOID; out_typmod = -1; out_scale = max_scale; return true; }
		out_type_oid = (first_oid != InvalidOid) ? first_oid : INT8OID;
		out_typmod = first_typmod;
		out_scale = max_scale;
		return true;
	}
	if (pg_strcasecmp(func->function_name.c_str(), "regexp_replace") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "btrim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "trim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "ltrim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "rtrim") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "replace") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "lower") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "upper") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "substring") == 0 ||
		pg_strcasecmp(func->function_name.c_str(), "substr") == 0 ||
		func->function_name == "||" ||
		func->function_name == "cast_to_text" ||
		pg_strcasecmp(func->function_name.c_str(), "textcat") == 0)
	{
		out_type_oid = TEXTOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (func->function_name == "+" || func->function_name == "-" ||
		func->function_name == "*" || func->function_name == "/" ||
		func->function_name == "%")
	{
		if (func->children.size() != 2)
			return false;
		Oid lhs_type = InvalidOid;
		Oid rhs_type = InvalidOid;
		int32 lhs_typmod = -1;
		int32 rhs_typmod = -1;
		int8_t lhs_scale = 0;
		int8_t rhs_scale = 0;
		if (!InferProjectionExprSchema(func->children[0].get(), cols, schema, lhs_type, lhs_typmod, lhs_scale) ||
			!InferProjectionExprSchema(func->children[1].get(), cols, schema, rhs_type, rhs_typmod, rhs_scale))
			return false;
		const Oid op_rettype = OidIsValid(func->op_oid) ? get_op_rettype(func->op_oid) : InvalidOid;
		if (op_rettype == INT2OID || op_rettype == INT4OID || op_rettype == INT8OID || op_rettype == DATEOID)
		{
			out_type_oid = op_rettype;
			out_typmod = -1;
			out_scale = 0;
			return true;
		}
		out_type_oid = NUMERICOID;
		out_typmod = -1;
		if (func->function_name == "*")
			out_scale = static_cast<int8_t>(lhs_scale + rhs_scale);
		else if (func->function_name == "/")
		{
			const bool has_const =
				dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[0].get())) != nullptr ||
				dynamic_cast<const BoundConstantExpression *>(UnwrapTransparentCastExpr(func->children[1].get())) != nullptr;
			int desired_scale = has_const
				? static_cast<int>(std::max<int8_t>(kProjectionConstDivisionScale, std::max(lhs_scale, rhs_scale)))
				: static_cast<int>(kProjectionDivisionScale);
			const int max_scale = 18 + static_cast<int>(lhs_scale) - static_cast<int>(rhs_scale);
			if (desired_scale > max_scale)
				desired_scale = max_scale;
			out_scale = static_cast<int8_t>(desired_scale > 0 ? desired_scale : 0);
		}
		else
			out_scale = static_cast<int8_t>(Max(lhs_scale, rhs_scale));
		return true;
	}
	if (func->function_name == "=" || func->function_name == "<>" || func->function_name == "!=" ||
		func->function_name == "<" || func->function_name == "<=" ||
		func->function_name == ">" || func->function_name == ">=" ||
		func->function_name == "~~" || func->function_name == "!~~" ||
		func->function_name == "~~*" || func->function_name == "!~~*" ||
		func->function_name == "is_null" || func->function_name == "is_not_null")
	{
		out_type_oid = BOOLOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	if (func->function_name == "prefix_slice")
	{
		out_type_oid = TEXTOID;
		out_typmod = -1;
		out_scale = 0;
		return true;
	}
	return false;
}

uint8_t
NextFreeSlot(const std::vector<ColumnSchema> &schema)
{
	uint8_t next_slot = 0;
	for (const ColumnSchema &col : schema)
	{
		const uint8_t candidate = static_cast<uint8_t>(col.chunk_slot + 1);
		if (candidate > next_slot)
			next_slot = candidate;
	}
	return next_slot;
}

uint8_t
NextFreeInt64Slot(const std::vector<ColumnSchema> &schema)
{
	return NextFreeSlot(schema);
}

uint8_t
NextFreeStringSlot(const std::vector<ColumnSchema> &schema)
{
	return NextFreeSlot(schema);
}

bool
ClassifyOptimizerAggregate(const BoundAggregateExpression *agg,
						   const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						   const std::vector<ColumnRef> &cols,
						   const std::vector<ColumnSchema> &schema,
						   std::vector<ProjectStep> &project_steps,
						   std::vector<ProjectExprDesc> &project_exprs,
						   std::vector<char> &project_string_consts,
						   std::vector<MaterializedOptExpr> &materialized_exprs,
						   uint8_t &next_int64_slot,
						   AggFuncDesc &out_desc,
						   TdcAggKind &out_kind,
						   int16_t &out_numeric_scale,
						   Oid &out_type_oid,
						   bool &out_input_is_string)
{
	if (agg == nullptr)
		return false;
	out_desc = AggFuncDesc{static_cast<Oid>(agg->agg_oid), InvalidOid, InvalidOid, 0, 0};
	out_numeric_scale = 0;
	out_type_oid = InvalidOid;
	out_input_is_string = false;

	if (agg->children.empty())
	{
		if (pg_strcasecmp(agg->function_name.c_str(), "count") == 0)
		{
			out_kind = TdcAggKind::COUNT_STAR;
			return true;
		}
		return false;
	}
	if (agg->children.size() != 1)
		return false;

	const Expression *arg = agg->children[0].get();
	const auto *bare_arg = UnwrapTransparentCastColumn(arg);
	ColumnRef bare_ref{};
	const ColumnSchema *bare_col = nullptr;
	bool is_bare_ref = false;
	if (bare_arg != nullptr)
	{
		is_bare_ref = LookupNamedExprInputColumn(bare_arg, input_outputs, cols, schema, bare_ref, bare_col);
		if (pg_yaap_trace_hooks && agg->is_distinct)
		{
			elog(LOG,
				 "pg_yaap: count distinct lookup expr=%s.%s binding=(%zu,%zu) matched=%d decode=%d slot=%u typmod=%d input_outputs=%zu",
				 bare_arg->table_name.c_str(),
				 bare_arg->column_name.c_str(),
				 bare_arg->binding.table_index.index,
				 bare_arg->binding.column_index.index,
				 is_bare_ref ? 1 : 0,
				 bare_col != nullptr ? static_cast<int>(bare_col->decode_kind) : -1,
				 bare_col != nullptr ? static_cast<unsigned>(bare_col->chunk_slot) : 0,
				 bare_col != nullptr ? bare_col->typmod : -1,
				 input_outputs != nullptr ? input_outputs->size() : 0);
			if (input_outputs != nullptr)
			{
				for (size_t i = 0; i < input_outputs->size(); ++i)
					elog(LOG,
						 "pg_yaap: count distinct available_output[%zu]=%s.%s binding=(%zu,%zu)",
						 i,
						 (*input_outputs)[i].table_name.c_str(),
						 (*input_outputs)[i].column_name.c_str(),
						 (*input_outputs)[i].binding.table_index.index,
						 (*input_outputs)[i].binding.column_index.index);
			}
		}
	}

	if (pg_strcasecmp(agg->function_name.c_str(), "count") == 0)
	{
		if (!is_bare_ref || bare_col == nullptr)
		{
			int8_t lowered_scale = 0;
			uint8_t lowered_slot = 0;
			Oid arg_oid = InvalidOid;
			int32 arg_typmod = -1;
			int8_t arg_scale = 0;
			const bool is_str_expr =
				InferProjectionExprSchema(arg, cols, schema, arg_oid, arg_typmod, arg_scale) &&
				IsStringTypeOid(arg_oid);
			if (LookupCachedOptimizerExpr(arg, &materialized_exprs, lowered_scale, lowered_slot))
			{
				out_desc.input_col_idx = lowered_slot;
				out_input_is_string = is_str_expr;
				out_kind = agg->is_distinct ? TdcAggKind::COUNT_DISTINCT_NONNULL : TdcAggKind::COUNT_NONNULL;
				return true;
			}
			const uint16_t first = static_cast<uint16_t>(project_steps.size());
			const size_t saved_str_len = project_string_consts.size();
			const uint8_t saved_slot = next_int64_slot;
			bool ok = false;
			if (is_str_expr)
			{
				ok = LowerProjectionStringExpr(arg, project_steps, project_string_consts,
					next_int64_slot, cols, schema, lowered_slot);
				lowered_scale = 0;
			}
			else
			{
				ok = LowerOptimizerExpr(arg, project_steps, next_int64_slot, cols, schema,
					&materialized_exprs, lowered_scale, lowered_slot, true, &project_string_consts);
			}
			if (!ok)
			{
				project_steps.resize(first);
				project_string_consts.resize(saved_str_len);
				next_int64_slot = saved_slot;
				if (pg_yaap_trace_hooks && agg->is_distinct)
					elog(LOG, "pg_yaap: count distinct non-bare expr lowering failed");
				return false;
			}
			const uint16_t n_steps = static_cast<uint16_t>(project_steps.size() - first);
			if (n_steps > 0)
			{
				project_exprs.push_back(ProjectExprDesc{first, n_steps, lowered_slot, lowered_scale, 0});
				materialized_exprs.push_back(MaterializedOptExpr{arg, lowered_scale, lowered_slot});
			}
			out_desc.input_col_idx = lowered_slot;
			out_input_is_string = is_str_expr;
			out_kind = agg->is_distinct ? TdcAggKind::COUNT_DISTINCT_NONNULL : TdcAggKind::COUNT_NONNULL;
			return true;
		}
		if (bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			bare_col->decode_kind == ColumnDecodeKind::INT32_DATE)
		{
			if (next_int64_slot >= kDataChunkMaxSlots)
				return false;
			const uint16_t first = static_cast<uint16_t>(project_steps.size());
			const uint8_t cast_slot = next_int64_slot++;
			project_steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, bare_col->chunk_slot, 0, cast_slot, 0});
			project_exprs.push_back(ProjectExprDesc{first, 1, cast_slot, 0, 0});
			materialized_exprs.push_back(MaterializedOptExpr{arg, 0, cast_slot});
			out_desc.input_col_idx = cast_slot;
		}
		else if (bare_col->decode_kind == ColumnDecodeKind::INT64_INT8 ||
				 bare_col->decode_kind == ColumnDecodeKind::INT64_NUMERIC_SCALED)
		{
			out_desc.input_col_idx = bare_col->chunk_slot;
		}
		else if (bare_col->decode_kind == ColumnDecodeKind::STRING_REF)
		{
			out_desc.input_col_idx = bare_col->chunk_slot;
			out_input_is_string = true;
		}
		else
		{
			if (pg_yaap_trace_hooks && bare_arg != nullptr)
				elog(LOG,
					 "pg_yaap: count distinct unsupported decode=%d expr=%s.%s binding=(%zu,%zu) slot=%u typmod=%d",
					 static_cast<int>(bare_col->decode_kind),
					 bare_arg->table_name.c_str(),
					 bare_arg->column_name.c_str(),
					 bare_arg->binding.table_index.index,
					 bare_arg->binding.column_index.index,
					 static_cast<unsigned>(bare_col->chunk_slot),
					 bare_col->typmod);
			return false;
		}
		out_kind = agg->is_distinct ? TdcAggKind::COUNT_DISTINCT_NONNULL : TdcAggKind::COUNT_NONNULL;
		return true;
	}

	if (pg_strcasecmp(agg->function_name.c_str(), "sum") == 0)
	{
		Oid arg_type_oid = InvalidOid;
		int32 arg_typmod = -1;
		int8_t arg_scale = 0;
		const bool intlike_expr =
			InferProjectionExprSchema(arg, cols, schema, arg_type_oid, arg_typmod, arg_scale) &&
			arg_scale == 0 &&
			(arg_type_oid == BOOLOID || arg_type_oid == INT2OID || arg_type_oid == INT4OID || arg_type_oid == INT8OID);
		if (is_bare_ref && bare_col != nullptr &&
			(bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 || bare_col->decode_kind == ColumnDecodeKind::INT64_INT8))
		{
			if (bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			bare_col->decode_kind == ColumnDecodeKind::INT32_DATE)
			{
				if (next_int64_slot >= kDataChunkMaxSlots)
					return false;
				const uint16_t first = static_cast<uint16_t>(project_steps.size());
				const uint8_t cast_slot = next_int64_slot++;
				project_steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, bare_col->chunk_slot, 0, cast_slot, 0});
				project_exprs.push_back(ProjectExprDesc{first, 1, cast_slot, 0, 0});
				materialized_exprs.push_back(MaterializedOptExpr{arg, 0, cast_slot});
				out_desc.input_col_idx = cast_slot;
			}
			else
				out_desc.input_col_idx = bare_col->chunk_slot;
			out_kind = TdcAggKind::SUM_INT64;
			return true;
		}
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: classify sum fallback bare_ref=%d decode=%d typmod=%d arg_type=%d",
				 is_bare_ref ? 1 : 0,
				 bare_col != nullptr ? static_cast<int>(bare_col->decode_kind) : -1,
				 bare_col != nullptr ? bare_col->typmod : -1,
				 arg != nullptr ? static_cast<int>(arg->type) : -1);
		out_kind = intlike_expr ? TdcAggKind::SUM_INT64 : TdcAggKind::SUM_NUMERIC;
	}
	else if (pg_strcasecmp(agg->function_name.c_str(), "avg") == 0 ||
			 pg_strcasecmp(agg->function_name.c_str(), "stddev_samp") == 0 ||
			 pg_strcasecmp(agg->function_name.c_str(), "stddev") == 0)
	{
		out_kind = (pg_strcasecmp(agg->function_name.c_str(), "avg") == 0)
			? TdcAggKind::AVG_NUMERIC
			: TdcAggKind::STDDEV_SAMP;
		if (is_bare_ref && bare_col != nullptr && bare_col->decode_kind == ColumnDecodeKind::INT32_INT4)
		{
			if (next_int64_slot >= kDataChunkMaxSlots)
				return false;
			const uint16_t first = static_cast<uint16_t>(project_steps.size());
			const uint8_t cast_slot = next_int64_slot++;
			project_steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, bare_col->chunk_slot, 0, cast_slot, 0});
			project_exprs.push_back(ProjectExprDesc{first, 1, cast_slot, 0, 0});
			materialized_exprs.push_back(MaterializedOptExpr{arg, 0, cast_slot});
			out_desc.input_col_idx = cast_slot;
			out_numeric_scale = static_cast<int16_t>(kAvgNumericExtraScale);
			return true;
		}
	}
	else if (pg_strcasecmp(agg->function_name.c_str(), "min") == 0)
	{
		Oid arg_type_oid = InvalidOid;
		int32 arg_typmod = -1;
		int8_t arg_scale = 0;
		const bool intlike_expr =
			InferProjectionExprSchema(arg, cols, schema, arg_type_oid, arg_typmod, arg_scale) &&
			arg_scale == 0 &&
			(arg_type_oid == BOOLOID || arg_type_oid == INT2OID || arg_type_oid == INT4OID ||
			 arg_type_oid == INT8OID || arg_type_oid == DATEOID || arg_type_oid == TIMESTAMPOID);
		if (is_bare_ref && bare_col != nullptr &&
			(bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			 bare_col->decode_kind == ColumnDecodeKind::INT32_DATE ||
			 bare_col->decode_kind == ColumnDecodeKind::INT64_INT8))
		{
			if (bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
				bare_col->decode_kind == ColumnDecodeKind::INT32_DATE)
			{
				if (next_int64_slot >= kDataChunkMaxSlots)
					return false;
				const uint16_t first = static_cast<uint16_t>(project_steps.size());
				const uint8_t cast_slot = next_int64_slot++;
				project_steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, bare_col->chunk_slot, 0, cast_slot, 0});
				project_exprs.push_back(ProjectExprDesc{first, 1, cast_slot, 0, 0});
				materialized_exprs.push_back(MaterializedOptExpr{arg, 0, cast_slot});
				out_desc.input_col_idx = cast_slot;
			}
			else
				out_desc.input_col_idx = bare_col->chunk_slot;
			out_kind = TdcAggKind::MIN_INT64;
			out_type_oid = bare_col->type_oid;
			return true;
		}
		if (is_bare_ref && bare_col != nullptr && bare_col->decode_kind == ColumnDecodeKind::STRING_REF)
		{
			out_desc.input_col_idx = bare_col->chunk_slot;
			out_kind = TdcAggKind::MIN_STRING;
			out_type_oid = bare_col->type_oid;
			out_input_is_string = true;
			return true;
		}
		out_kind = intlike_expr ? TdcAggKind::MIN_INT64 : TdcAggKind::MIN_NUMERIC;
		if (intlike_expr)
			out_type_oid = arg_type_oid;
	}
	else if (pg_strcasecmp(agg->function_name.c_str(), "max") == 0)
	{
		Oid arg_type_oid = InvalidOid;
		int32 arg_typmod = -1;
		int8_t arg_scale = 0;
		const bool intlike_expr =
			InferProjectionExprSchema(arg, cols, schema, arg_type_oid, arg_typmod, arg_scale) &&
			arg_scale == 0 &&
			(arg_type_oid == BOOLOID || arg_type_oid == INT2OID || arg_type_oid == INT4OID ||
			 arg_type_oid == INT8OID || arg_type_oid == DATEOID || arg_type_oid == TIMESTAMPOID);
		if (is_bare_ref && bare_col != nullptr &&
			(bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
			 bare_col->decode_kind == ColumnDecodeKind::INT32_DATE ||
			 bare_col->decode_kind == ColumnDecodeKind::INT64_INT8))
		{
			if (bare_col->decode_kind == ColumnDecodeKind::INT32_INT4 ||
				bare_col->decode_kind == ColumnDecodeKind::INT32_DATE)
			{
				if (next_int64_slot >= kDataChunkMaxSlots)
					return false;
				const uint16_t first = static_cast<uint16_t>(project_steps.size());
				const uint8_t cast_slot = next_int64_slot++;
				project_steps.push_back(ProjectStep{ProjectOp::INT32_TO_INT64_VAR, bare_col->chunk_slot, 0, cast_slot, 0});
				project_exprs.push_back(ProjectExprDesc{first, 1, cast_slot, 0, 0});
				materialized_exprs.push_back(MaterializedOptExpr{arg, 0, cast_slot});
				out_desc.input_col_idx = cast_slot;
			}
			else
				out_desc.input_col_idx = bare_col->chunk_slot;
			out_kind = TdcAggKind::MAX_INT64;
			out_type_oid = bare_col->type_oid;
			return true;
		}
		if (is_bare_ref && bare_col != nullptr && bare_col->decode_kind == ColumnDecodeKind::STRING_REF)
		{
			out_desc.input_col_idx = bare_col->chunk_slot;
			out_kind = TdcAggKind::MAX_STRING;
			out_type_oid = bare_col->type_oid;
			out_input_is_string = true;
			return true;
		}
		out_kind = intlike_expr ? TdcAggKind::MAX_INT64 : TdcAggKind::MAX_NUMERIC;
		if (intlike_expr)
			out_type_oid = arg_type_oid;
	}
	else
		return false;

	if (is_bare_ref && bare_col != nullptr)
	{
		int8_t scale = 0;
		if (!ColumnNumericScale(*bare_col, scale))
		{
			if (pg_yaap_trace_hooks)
				elog(LOG,
					 "pg_yaap: classify aggregate bare ref scale lookup failed fn=%s decode=%d typmod=%d",
					 agg->function_name.c_str(),
					 static_cast<int>(bare_col->decode_kind),
					 bare_col->typmod);
			return false;
		}
		out_desc.input_col_idx = bare_col->chunk_slot;
		out_numeric_scale = (out_kind == TdcAggKind::AVG_NUMERIC || out_kind == TdcAggKind::STDDEV_SAMP)
			? static_cast<int16_t>(scale + kAvgNumericExtraScale) : scale;
		return true;
	}

	int8_t lowered_scale = 0;
	uint8_t lowered_slot = 0;
	if (LookupCachedOptimizerExpr(arg, &materialized_exprs, lowered_scale, lowered_slot))
	{
		out_desc.input_col_idx = lowered_slot;
		out_numeric_scale = (out_kind == TdcAggKind::AVG_NUMERIC || out_kind == TdcAggKind::STDDEV_SAMP)
			? static_cast<int16_t>(lowered_scale + kAvgNumericExtraScale) : lowered_scale;
		return true;
	}

	const uint16_t first_step_idx = static_cast<uint16_t>(project_steps.size());
	if (!LowerOptimizerExpr(arg, project_steps, next_int64_slot, cols, schema, &materialized_exprs, lowered_scale, lowered_slot, true, &project_string_consts))
	{
		if (pg_yaap_trace_hooks)
			elog(LOG,
				 "pg_yaap: classify aggregate expr lowering failed fn=%s arg_type=%d steps_before=%u steps_after=%zu",
				 agg->function_name.c_str(),
				 arg != nullptr ? static_cast<int>(arg->type) : -1,
				 first_step_idx,
				 project_steps.size());
		return false;
	}
	if (project_steps.size() > first_step_idx)
	{
		project_exprs.push_back(ProjectExprDesc{
			first_step_idx,
			static_cast<uint16_t>(project_steps.size() - first_step_idx),
			lowered_slot,
			lowered_scale,
			0});
		materialized_exprs.push_back(MaterializedOptExpr{arg, lowered_scale, lowered_slot});
	}
	out_desc.input_col_idx = lowered_slot;
	out_numeric_scale = (out_kind == TdcAggKind::AVG_NUMERIC || out_kind == TdcAggKind::STDDEV_SAMP)
		? static_cast<int16_t>(lowered_scale + kAvgNumericExtraScale) : lowered_scale;
	return true;
}

bool
BuildOptimizerAggOutput(const PhysicalHashAggregate &agg,
						const std::vector<yaap::PhysicalOperator::OutputColumn> *input_outputs,
						const std::vector<ColumnRef> &input_cols,
						const std::vector<ColumnSchema> &input_schema,
						const AggBuildState &agg_state,
						std::vector<ColumnRef> &out_cols,
						std::vector<ColumnSchema> &out_schema)
{
	out_cols.clear();
	out_schema.clear();
	if (agg.groups.size() + agg.expressions.size() > kDataChunkMaxSlots)
		return false;

	for (size_t i = 0; i < agg.groups.size(); ++i)
	{
		ColumnSchema cs{};
		if (i < agg_state.group_schemas.size())
		{
			cs = agg_state.group_schemas[i];
		}
		else
		{
			const auto *col_expr = dynamic_cast<const BoundColumnRefExpression *>(agg.groups[i]);
			if (col_expr == nullptr)
				return false;
			ColumnRef ref{};
			const ColumnSchema *src = nullptr;
			if ((!LookupNamedExprInputColumn(col_expr, input_outputs, input_cols, input_schema, ref, src) ||
				 src == nullptr) &&
				(!LookupBindingColumn(col_expr->binding, input_cols, input_schema, ref, src) ||
				 src == nullptr))
				return false;
			cs = *src;
		}
		cs.chunk_slot = static_cast<uint8_t>(i);
		cs.src_attno = 0;
		out_schema.push_back(cs);
		out_cols.push_back(BindingToColumnRef(yaap::ColumnBinding{
			agg.group_index,
			yaap::ProjectionIndex{i}}));
	}

	for (size_t i = 0; i < agg_state.agg_kinds.size(); ++i)
	{
		ColumnSchema cs{};
		cs.chunk_slot = static_cast<uint8_t>(agg.groups.size() + i);
		cs.src_attno = 0;
		cs._pad0 = 0;
		switch (agg_state.agg_kinds[i])
		{
			case TdcAggKind::COUNT_STAR:
			case TdcAggKind::COUNT_NONNULL:
			case TdcAggKind::COUNT_DISTINCT_NONNULL:
			case TdcAggKind::SUM_INT64:
				cs.type_oid = INT8OID;
				cs.typmod = -1;
				cs.typlen = 8;
				cs.typbyval = true;
				cs.decode_kind = ColumnDecodeKind::INT64_INT8;
				break;
			case TdcAggKind::MIN_INT64:
			case TdcAggKind::MAX_INT64:
			{
				const Oid oid = (i < agg_state.agg_out_type_oids.size() && OidIsValid(agg_state.agg_out_type_oids[i]))
					? agg_state.agg_out_type_oids[i] : INT8OID;
				cs.type_oid = oid;
				cs.typmod = -1;
				cs.typlen = (oid == INT2OID) ? 2 : ((oid == INT4OID || oid == DATEOID) ? 4 : 8);
				cs.typbyval = true;
				cs.decode_kind = ColumnDecodeKind::INT64_INT8;
				break;
			}
			case TdcAggKind::SUM_NUMERIC:
			case TdcAggKind::AVG_NUMERIC:
			case TdcAggKind::STDDEV_SAMP:
				cs.type_oid = NUMERICOID;
				cs.typmod = MakeNumericTypmod(38, agg_state.agg_numeric_scales[i]);
				cs.typlen = -1;
				cs.typbyval = false;
				cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
				break;
			case TdcAggKind::MIN_NUMERIC:
			case TdcAggKind::MAX_NUMERIC:
				cs.type_oid = NUMERICOID;
				cs.typmod = MakeNumericTypmod(18, agg_state.agg_numeric_scales[i]);
				cs.typlen = -1;
				cs.typbyval = false;
				cs.decode_kind = ColumnDecodeKind::INT64_NUMERIC_SCALED;
				break;
			case TdcAggKind::MIN_STRING:
			case TdcAggKind::MAX_STRING:
			{
				const Oid oid = (i < agg_state.agg_out_type_oids.size() && OidIsValid(agg_state.agg_out_type_oids[i]))
					? agg_state.agg_out_type_oids[i] : TEXTOID;
				cs.type_oid = oid;
				cs.typmod = -1;
				cs.typlen = -1;
				cs.typbyval = false;
				cs.decode_kind = ColumnDecodeKind::STRING_REF;
				break;
			}
			default:
				return false;
		}
		out_schema.push_back(cs);
		out_cols.push_back(ColumnRef{
			static_cast<Index>(agg.aggregate_index.index + 1),
			static_cast<AttrNumber>(i + 1)});
	}

	return out_cols.size() == out_schema.size();
}

bool
CollectJoinKeys(const Expression *expr,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *left_outputs,
				const std::vector<ColumnRef> &left_cols,
				const std::vector<ColumnSchema> &left_schema,
				const std::vector<yaap::PhysicalOperator::OutputColumn> *right_outputs,
				const std::vector<ColumnRef> &right_cols,
				const std::vector<ColumnSchema> &right_schema,
				std::vector<ColumnRef> &left_keys,
				std::vector<ColumnRef> &right_keys,
				std::vector<Expression *> &residuals)
{
	if (expr == nullptr)
		return false;
	if (expr->type == ExpressionType::BOUND_CONJUNCTION)
	{
		const auto *conj = static_cast<const BoundConjunctionExpression *>(expr);
		if (conj->bool_expr_type != AND_EXPR)
		{
			residuals.push_back(const_cast<Expression *>(expr));
			return true;
		}
		for (const auto &child : conj->children)
		{
			if (!CollectJoinKeys(child.get(),
								 left_outputs,
								 left_cols,
								 left_schema,
								 right_outputs,
								 right_cols,
								 right_schema,
								 left_keys,
								 right_keys,
								 residuals))
				return false;
		}
		return true;
	}
	if (expr->type != ExpressionType::BOUND_FUNCTION)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *func = static_cast<const BoundFunctionExpression *>(expr);
	if (func->function_name != "=" || func->children.size() != 2)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}
	const auto *lhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[0].get());
	const auto *rhs = dynamic_cast<const BoundColumnRefExpression *>(func->children[1].get());
	if (lhs == nullptr || rhs == nullptr)
	{
		residuals.push_back(const_cast<Expression *>(expr));
		return true;
	}

	ColumnRef lhs_left_ref{};
	ColumnRef lhs_right_ref{};
	ColumnRef rhs_left_ref{};
	ColumnRef rhs_right_ref{};
	const ColumnSchema *lhs_left_schema = nullptr;
	const ColumnSchema *lhs_right_schema = nullptr;
	const ColumnSchema *rhs_left_schema = nullptr;
	const ColumnSchema *rhs_right_schema = nullptr;
	const bool lhs_left = LookupNamedExprInputColumn(lhs, left_outputs, left_cols, left_schema, lhs_left_ref, lhs_left_schema);
	const bool lhs_right = LookupNamedExprInputColumn(lhs, right_outputs, right_cols, right_schema, lhs_right_ref, lhs_right_schema);
	const bool rhs_left = LookupNamedExprInputColumn(rhs, left_outputs, left_cols, left_schema, rhs_left_ref, rhs_left_schema);
	const bool rhs_right = LookupNamedExprInputColumn(rhs, right_outputs, right_cols, right_schema, rhs_right_ref, rhs_right_schema);
	if (lhs_left && rhs_right &&
		lhs_left_schema != nullptr && rhs_right_schema != nullptr &&
		lhs_left_schema->decode_kind == rhs_right_schema->decode_kind)
	{
		left_keys.push_back(lhs_left_ref);
		right_keys.push_back(rhs_right_ref);
		return true;
	}
	if (lhs_right && rhs_left &&
		lhs_right_schema != nullptr && rhs_left_schema != nullptr &&
		lhs_right_schema->decode_kind == rhs_left_schema->decode_kind)
	{
		left_keys.push_back(rhs_left_ref);
		right_keys.push_back(lhs_right_ref);
		return true;
	}
	if (pg_yaap_trace_hooks &&
		((lhs_left || lhs_right) && (rhs_left || rhs_right)))
		elog(LOG,
			 "pg_yaap: collect join keys schema mismatch lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d) lhs_left_decode=%d lhs_right_decode=%d rhs_left_decode=%d rhs_right_decode=%d",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0,
			 lhs_left_schema != nullptr ? static_cast<int>(lhs_left_schema->decode_kind) : -1,
			 lhs_right_schema != nullptr ? static_cast<int>(lhs_right_schema->decode_kind) : -1,
			 rhs_left_schema != nullptr ? static_cast<int>(rhs_left_schema->decode_kind) : -1,
			 rhs_right_schema != nullptr ? static_cast<int>(rhs_right_schema->decode_kind) : -1);
	if (pg_yaap_trace_hooks)
		elog(LOG,
			 "pg_yaap: collect join keys side miss lhs=(%zu,%zu left=%d right=%d) rhs=(%zu,%zu left=%d right=%d)",
			 lhs->binding.table_index.index,
			 lhs->binding.column_index.index,
			 lhs_left ? 1 : 0,
			 lhs_right ? 1 : 0,
			 rhs->binding.table_index.index,
			 rhs->binding.column_index.index,
			 rhs_left ? 1 : 0,
			 rhs_right ? 1 : 0);
	residuals.push_back(const_cast<Expression *>(expr));
	return true;
}

static bool
HasOuterHashJoin(const PipelineOperator *op)
{
	if (op == nullptr)
		return false;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::WINDOW)
		return true;
	if (op->type() == pg_yaap::pipeline::PhysicalOperatorType::HASH_JOIN) {
		const auto *join = static_cast<const PipelineHashJoin *>(op);
		if (join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::LEFT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::RIGHT ||
			join->join_mode() == pg_yaap::pipeline::HashJoinMatchMode::FULL)
			return true;
	}
	for (const auto &child : op->children())
		if (HasOuterHashJoin(child.get()))
			return true;
	return false;
}

std::unique_ptr<PipelineOperator>
BuildOutputContract(OptimizerNodeTranslation &node,
					QueryDesc *queryDesc,
					PgYaapQueryState *state)
{
	if (node.op == nullptr || state == nullptr || state->runtime_dsa == nullptr || node.schema.empty())
		return nullptr;
	TupleDataLayout output_layout;
	if (!BuildColumnOnlyLayout(node.schema, output_layout))
		return nullptr;
	if (HasOuterHashJoin(node.op.get()))
		TupleDataLayoutEnableValidity(&output_layout);
	dsa_pointer output_schema_dp = BuildSchemaDescriptorFromColumns(node.schema, state->runtime_dsa);
	dsa_pointer output_layout_dp = SerializeTupleDataLayout(output_layout, state->runtime_dsa);
	if (!DsaPointerIsValid(output_schema_dp) || !DsaPointerIsValid(output_layout_dp))
		return nullptr;
	const bool topn_output =
		!node.final_sort_keys.empty() &&
		node.limit_count > 0;
	const bool unsorted_limit_output =
		node.final_sort_keys.empty() &&
		node.limit_count > 0;
	const uint64_t keep_rows_u64 = (node.limit_count > 0)
		? (node.limit_offset <= UINT64_MAX - node.limit_count
			? node.limit_offset + node.limit_count
			: UINT64_MAX)
		: 0;
	uint32_t row_capacity = EstimateInitialResultRows(queryDesc, node.estimated_groups);
	if (topn_output)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(row_capacity, node.limit_count)));
	else if (unsorted_limit_output && keep_rows_u64 <= 4096)
		row_capacity = static_cast<uint32_t>(std::max<uint64_t>(1, keep_rows_u64));
	dsa_pointer segment_arena_dp = InvalidDsaPointer;
	dsa_pointer buffer_state_dp = InvalidDsaPointer;
	if (state->runtime_dsm != nullptr)
	{
		shm_toc *toc = shm_toc_attach(pipeline::PIPELINE_DSM_MAGIC,
			dsm_segment_address(state->runtime_dsm));
		if (toc != nullptr)
		{
			auto *control = static_cast<pipeline::PipelineSharedControl *>(
				shm_toc_lookup(toc, pipeline::PIPELINE_DSM_KEY_CONTROL, true));
			if (control != nullptr)
			{
				segment_arena_dp = control->shared_segment_arena_root;
				buffer_state_dp = control->buffer_state_root;
			}
		}
	}
	/* Small Top-N retains a bounded replacement table; unsorted small LIMIT
	 * stops accepting rows after offset + limit; larger ordered output streams
	 * segments into PostgreSQL external sort on the leader. */
	if ((topn_output && node.limit_count <= 4096) ||
		(unsorted_limit_output && keep_rows_u64 <= 4096))
	{
		segment_arena_dp = InvalidDsaPointer;
		buffer_state_dp = InvalidDsaPointer;
	}
	const dsa_pointer output_payload_dp = BuildOutputTdc(state->runtime_dsa,
		output_layout_dp, output_layout, row_capacity, segment_arena_dp, buffer_state_dp);
	if (!DsaPointerIsValid(output_payload_dp))
		return nullptr;
	if (auto *output_payload = static_cast<pipeline::OutputSharedPayload *>(
			dsa_get_address(state->runtime_dsa, output_payload_dp)))
		output_payload->skip_emit_rows = node.limit_offset;
	const dsa_pointer final_sort_keys_dp = BuildFilterArray(state->runtime_dsa,
		node.final_sort_keys.data(),
		sizeof(SortKeyDesc),
		node.final_sort_keys.size());
	if (!node.final_sort_keys.empty() && !DsaPointerIsValid(final_sort_keys_dp))
		return nullptr;

	auto output_op = std::make_unique<OutputSink>(
		queryDesc->dest,
		queryDesc->tupDesc,
		static_cast<int>(queryDesc->operation),
		output_schema_dp,
		output_layout_dp,
		final_sort_keys_dp,
		static_cast<uint16_t>(node.final_sort_keys.size()),
		output_payload_dp,
		row_capacity,
		node.limit_count,
		nullptr);
	output_op->SetSkipEmitRows(node.limit_offset);
	output_op->AddChild(std::move(node.op));
	return output_op;
}

}  // namespace pg_yaap::optimizer_translator_detail
