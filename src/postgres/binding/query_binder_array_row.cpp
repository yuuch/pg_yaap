#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/binding/pg_query_readonly.hpp"
#include "postgres/compat/pg_compat.h"
#include "postgres/binding/query_binder_internal.hpp"

extern "C" {
#include "utils/fmgroids.h"
}

#include <cctype>

namespace yaap::postgres {

using namespace binder_detail;

namespace {

bool
TryParsePositiveIntConstant(yaap::Expression *expr, int &out_value)
{
	const auto *constant = dynamic_cast<const yaap::BoundConstantExpression *>(expr);
	if (constant == nullptr || constant->IsNull())
		return false;
	if (constant->val.HasInt64())
	{
		const int64_t iv = constant->val.GetInt64();
		if (iv <= 0 || iv > std::numeric_limits<int>::max())
			return false;
		out_value = static_cast<int>(iv);
		return true;
	}
	char *end = nullptr;
	errno = 0;
	const std::string &txt = constant->Text();
	long parsed = std::strtol(txt.c_str(), &end, 10);
	if (errno != 0 || end == txt.c_str())
		return false;
	while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)))
		++end;
	if (*end != '\0' || parsed <= 0 || parsed > std::numeric_limits<int>::max())
		return false;
	out_value = static_cast<int>(parsed);
	return true;
}

const yaap::BoundColumnRefExpression *
UnwrapPrefixBaseColumn(const yaap::Expression *expr)
{
	if (expr == nullptr)
		return nullptr;
	if (const auto *column = dynamic_cast<const yaap::BoundColumnRefExpression *>(expr))
		return column;
	if (expr->type == yaap::ExpressionType::BOUND_CAST)
	{
		const auto *cast = static_cast<const yaap::BoundCastExpression *>(expr);
		const NativeKernelId kid = cast->bound_fn.native_kernel_id;
		/* Never strip kCastBpcharTrim: rewriting substring(char(n), 1, k) to
		 * LIKE on the raw padded column would skip trailing-space trimming. */
		if (kid == NativeKernelId::kCastReinterpret)
			return UnwrapPrefixBaseColumn(cast->child.get());
		return nullptr;
	}
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->children.size() != 1)
		return nullptr;
	const bool transparent_cast =
		func->function_name == "text" ||
		func->function_name == "varchar";
	if (!transparent_cast)
		return nullptr;
	return UnwrapPrefixBaseColumn(func->children[0].get());
}

bool
IsPrefixSliceExpr(const yaap::Expression *expr,
				  const yaap::BoundColumnRefExpression *&out_base,
				  int &out_len)
{
	const auto *func = dynamic_cast<const yaap::BoundFunctionExpression *>(expr);
	if (func == nullptr || func->function_name != "prefix_slice" || func->children.size() != 2)
		return false;
	out_base = UnwrapPrefixBaseColumn(func->children[0].get());
	if (out_base == nullptr)
		return false;
	return TryParsePositiveIntConstant(func->children[1].get(), out_len);
}

std::unique_ptr<yaap::Expression>
BuildPrefixLikePredicate(const yaap::BoundColumnRefExpression &column,
						 const std::string &prefix)
{
	auto bf = FunctionRegistry::Instance().MakeNativeBoundFunction(
		NativeKernelId::kStrLike, "like",
		{column.return_type, LogicalType::Varchar(0, LogicalType::kFullCaps)},
		LogicalType::Boolean());
	auto like = std::make_unique<yaap::BoundFunctionExpression>("like", std::move(bf), LogicalType::Boolean());
	like->children.push_back(column.Clone());
	std::string pat;
	pat.reserve(prefix.size() + 1);
	for (char ch : prefix)
	{
		if (ch == '\\' || ch == '%' || ch == '_')
			pat.push_back('\\');
		pat.push_back(ch);
	}
	pat.push_back('%');
	auto pat_c = std::make_unique<yaap::BoundConstantExpression>(
		yaap::core::Value::Varchar(pat, LogicalType::Varchar(0, LogicalType::kFullCaps)));
	like->children.push_back(std::move(pat_c));
	return like;
}

}  // namespace

namespace binder_detail {

std::unique_ptr<yaap::Expression>
ExpandScalarArrayOp(std::unique_ptr<yaap::Expression> lhs,
					std::vector<std::unique_ptr<yaap::Expression>> elems,
					bool use_or,
					const std::string &opname,
					uint32_t opfuncid,
					uint32_t inputcollid,
					TypeRegistry &reg)
{
	if (elems.empty())
		return MakeTypedBoolConst(!use_or);

	auto conj = std::make_unique<yaap::BoundConjunctionExpression>(
		use_or ? yaap::ConjunctionKind::OR : yaap::ConjunctionKind::AND);
	for (size_t i = 0; i < elems.size(); ++i)
	{
		auto lhs_copy = (i + 1 == elems.size()) ? std::move(lhs) : lhs->Copy();
		if (!lhs_copy)
			throw yaap::UnsupportedQueryException("Failed to clone LHS for ScalarArrayOpExpr");
		std::vector<std::unique_ptr<yaap::Expression>> cmp_args;
		cmp_args.push_back(std::move(lhs_copy));
		cmp_args.push_back(std::move(elems[i]));
		conj->children.push_back(FunctionBinder::BindOpExpr(
			opname.c_str(),
			opfuncid,
			BOOLOID,
			-1,
			InvalidOid,
			inputcollid,
			std::move(cmp_args),
			reg));
	}
	return (conj->children.size() == 1) ? std::move(conj->children[0]) : std::move(conj);
}

std::unique_ptr<yaap::Expression>
ExpandRowCompareExpr(int cmptype,
					 const std::vector<RowComparePairMeta> &pairs,
					 std::vector<std::unique_ptr<yaap::Expression>> &largs,
					 std::vector<std::unique_ptr<yaap::Expression>> &rargs,
					 TypeRegistry &reg)
{
	if (pairs.empty() || largs.size() != pairs.size() || rargs.size() != pairs.size())
		throw yaap::UnsupportedQueryException("Invalid RowCompareExpr expansion state");

	const size_t n = pairs.size();
	const auto &last = pairs[n - 1];
	std::vector<std::unique_ptr<yaap::Expression>> last_args;
	last_args.push_back(std::move(largs[n - 1]));
	last_args.push_back(std::move(rargs[n - 1]));
	std::string last_name = LookupOpNameStr(static_cast<Oid>(last.last_opno));
	auto tail = FunctionBinder::BindOpExpr(
		last_name.c_str(),
		last.last_func,
		BOOLOID,
		-1,
		InvalidOid,
		last.input_collid,
		std::move(last_args),
		reg);

	const bool want_lt = (cmptype == PG_YAAP_COMPARE_LT || cmptype == PG_YAAP_COMPARE_LE);
	for (int i = static_cast<int>(n) - 2; i >= 0; --i)
	{
		const size_t idx = static_cast<size_t>(i);
		const RowComparePairMeta &meta = pairs[idx];
		const Oid strict_op = static_cast<Oid>(want_lt ? meta.lt_opno : meta.gt_opno);
		const uint32_t strict_func = want_lt ? meta.lt_func : meta.gt_func;
		const Oid opp_op = static_cast<Oid>(want_lt ? meta.gt_opno : meta.lt_opno);
		const uint32_t opp_func = want_lt ? meta.gt_func : meta.lt_func;
		const Oid eq_op = static_cast<Oid>(meta.eq_opno);
		const uint32_t eq_func = meta.eq_func;

		auto l_copy_1 = largs[idx]->Copy();
		auto r_copy_1 = rargs[idx]->Copy();
		auto l_copy_2 = largs[idx]->Copy();
		auto r_copy_2 = rargs[idx]->Copy();
		if (!l_copy_1 || !r_copy_1 || !l_copy_2 || !r_copy_2)
			throw yaap::UnsupportedQueryException("Failed to clone RowCompareExpr operands");

		std::vector<std::unique_ptr<yaap::Expression>> s_args;
		s_args.push_back(std::move(l_copy_1));
		s_args.push_back(std::move(r_copy_1));
		std::string s_name = LookupOpNameStr(strict_op);
		auto strict_cmp = FunctionBinder::BindOpExpr(
			s_name.c_str(), strict_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(s_args), reg);

		std::vector<std::unique_ptr<yaap::Expression>> o_args;
		o_args.push_back(std::move(l_copy_2));
		o_args.push_back(std::move(r_copy_2));
		std::string o_name = LookupOpNameStr(opp_op);
		auto opp_cmp = FunctionBinder::BindOpExpr(
			o_name.c_str(), opp_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(o_args), reg);

		std::vector<std::unique_ptr<yaap::Expression>> e_args;
		e_args.push_back(std::move(largs[idx]));
		e_args.push_back(std::move(rargs[idx]));
		std::string e_name = LookupOpNameStr(eq_op);
		auto eq_cmp = FunctionBinder::BindOpExpr(
			e_name.c_str(), eq_func, BOOLOID, -1, InvalidOid, meta.input_collid, std::move(e_args), reg);

		auto case_expr = std::make_unique<yaap::BoundCaseExpression>(LogicalType::Boolean());
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(strict_cmp), MakeTypedBoolConst(true)});
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(opp_cmp), MakeTypedBoolConst(false)});
		case_expr->case_checks.push_back(yaap::CaseCheck{std::move(eq_cmp), std::move(tail)});
		case_expr->else_expr = std::make_unique<yaap::BoundConstantExpression>(
			yaap::core::Value::Null(LogicalType::Boolean()));
		tail = std::move(case_expr);
	}
	return tail;
}

}  // namespace binder_detail

std::unique_ptr<yaap::Expression>
QueryBinder::BindArrayOrRowExpr(::Node *pg_expr)
{
	if (IsA(pg_expr, ScalarArrayOpExpr))
	{
		ScalarArrayOpExpr *saop = reinterpret_cast<ScalarArrayOpExpr *>(pg_expr);
		if (list_length(saop->args) != 2)
			throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr arity");

		::Node *lhs_node = static_cast<::Node *>(linitial(saop->args));
		::Node *rhs_node = static_cast<::Node *>(lsecond(saop->args));
		auto lhs = BindExpression(lhs_node);
		if (!lhs)
			throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr LHS");

		const std::string opname = LookupOpNameStr(saop->opno);
		const Oid opfuncid = InvokePgKernelCall([&]() { return get_opcode(saop->opno); });
		if (opname.empty() || !OidIsValid(opfuncid))
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr missing operator proc");

		std::vector<std::unique_ptr<yaap::Expression>> elem_exprs;
		bool expand_inline = false;
		bool all_const_elems = false;

		if (rhs_node != nullptr && IsA(rhs_node, Const))
		{
			Const *con = reinterpret_cast<Const *>(rhs_node);
			if (con->constisnull)
				return std::make_unique<yaap::BoundConstantExpression>(
					yaap::core::Value::Null(LogicalType::Boolean()));
			Oid elem_type = InvokePgKernelCall([&]() { return get_element_type(con->consttype); });
			if (!OidIsValid(elem_type))
				throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr non-array RHS");
			int16 typlen = 0;
			bool typbyval = false;
			char typalign = 0;
			InvokePgKernelCall([&]() {
				get_typlenbyvalalign(elem_type, &typlen, &typbyval, &typalign);
			});
			Datum *datums_raw = nullptr;
			bool *nulls_raw = nullptr;
			int nelems = 0;
			InvokePgKernelCall([&]() {
				ArrayType *arr_val = DatumGetArrayTypeP(con->constvalue);
				deconstruct_array(arr_val,
								  elem_type, typlen, typbyval, typalign,
								  &datums_raw, &nulls_raw, &nelems);
				if (reinterpret_cast<struct varlena *>(arr_val) !=
					reinterpret_cast<struct varlena *>(DatumGetPointer(con->constvalue)))
					pfree(arr_val);
			});
			ScopedPallocPtr<Datum> datums(datums_raw);
			ScopedPallocPtr<bool> nulls(nulls_raw);
			if (nelems > 65536)
				throw yaap::UnsupportedQueryException("ScalarArrayOpExpr exceeds rewrite threshold");
			elem_exprs.reserve(static_cast<size_t>(nelems));
			for (int i = 0; i < nelems; ++i)
				elem_exprs.push_back(BindConstDatum(
					static_cast<uint32_t>(elem_type),
					-1,
					static_cast<uint32_t>(saop->inputcollid),
					static_cast<uintptr_t>(datums.get()[i]),
					nulls.get()[i]));
			expand_inline = true;
			all_const_elems = true;
		}
		else if (rhs_node != nullptr && IsA(rhs_node, ArrayExpr) &&
				 !reinterpret_cast<ArrayExpr *>(rhs_node)->multidims &&
				 list_length(reinterpret_cast<ArrayExpr *>(rhs_node)->elements) <= 64 &&
				 !InvokePgKernelCall([lhs_node]() { return PgExprContainsVolatileReadOnly(lhs_node); }))
		{
			ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(rhs_node);
			elem_exprs.reserve(static_cast<size_t>(list_length(arr->elements)));
			all_const_elems = true;
			ListCell *lc;
			foreach(lc, arr->elements)
			{
				auto ec = BindExpression(static_cast<::Node *>(lfirst(lc)));
				if (!ec)
					throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr element");
				if (ec->type != yaap::ExpressionType::BOUND_CONSTANT)
					all_const_elems = false;
				elem_exprs.push_back(std::move(ec));
			}
			expand_inline = true;
		}
		else if (rhs_node != nullptr && IsA(rhs_node, ArrayCoerceExpr) &&
				 reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg != nullptr &&
				 IsA(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg, ArrayExpr) &&
				 !reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg)->multidims &&
				 list_length(reinterpret_cast<ArrayExpr *>(reinterpret_cast<ArrayCoerceExpr *>(rhs_node)->arg)->elements) <= 64 &&
				 !InvokePgKernelCall([lhs_node, rhs_node]() {
					 return PgExprContainsVolatileReadOnly(lhs_node) ||
							PgExprContainsVolatileReadOnly(rhs_node);
				 }))
		{
			ArrayCoerceExpr *ace = reinterpret_cast<ArrayCoerceExpr *>(rhs_node);
			ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(ace->arg);
			auto is_null_preserving_coercion = [](auto &&self, const yaap::Expression *e) -> bool {
				if (!e)
					return false;
				switch (e->type)
				{
					case yaap::ExpressionType::BOUND_CONSTANT:
					case yaap::ExpressionType::BOUND_COLUMN_REF:
					case yaap::ExpressionType::BOUND_PARAM:
					case yaap::ExpressionType::BOUND_SQL_VALUE:
					case yaap::ExpressionType::BOUND_SUBQUERY:
					case yaap::ExpressionType::BOUND_AGGREGATE:
						return true;
					case yaap::ExpressionType::BOUND_CAST:
					{
						const auto *cast = static_cast<const yaap::BoundCastExpression *>(e);
						const bool strict_cast = !cast->try_cast &&
							(!cast->bound_fn.IsValid() ||
							 cast->bound_fn.IsNative() ||
							 cast->bound_fn.properties.default_null_behavior);
						return strict_cast && self(self, cast->child.get());
					}
					case yaap::ExpressionType::BOUND_FUNCTION:
					{
						const auto *fn = static_cast<const yaap::BoundFunctionExpression *>(e);
						if (fn->winref != 0)
							return true;
						const bool strict_fn = fn->bound_fn.IsValid() &&
							(fn->bound_fn.IsNative()
								? !yaap::core::IsNativeNonStrictKernel(
									  fn->bound_fn.native_kernel_id, fn->bound_fn.bind_data)
								: fn->bound_fn.properties.default_null_behavior);
						if (!strict_fn)
							return false;
						for (const auto &ch : fn->children)
						{
							if (!self(self, ch.get()))
								return false;
						}
						return true;
					}
					default:
						return false;
				}
			};

			const Oid target_elem_oid = ace->elemexpr != nullptr
				? SafeExprType(reinterpret_cast<const ::Node *>(ace->elemexpr))
				: InvokePgKernelCall([&]() { return get_element_type(ace->resulttype); });
			const int32 target_elem_typmod = ace->elemexpr != nullptr
				? SafeExprTypmod(reinterpret_cast<const ::Node *>(ace->elemexpr))
				: ace->resulttypmod;
			const Oid target_elem_coll = ace->elemexpr != nullptr
				? SafeExprCollation(reinterpret_cast<const ::Node *>(ace->elemexpr))
				: ace->resultcollid;
			const LogicalType target_elem_lt = OidIsValid(target_elem_oid)
				? TypeBinder::BindType(
					  static_cast<uint32_t>(target_elem_oid),
					  target_elem_typmod,
					  static_cast<uint32_t>(target_elem_coll),
					  type_registry_).logical_type
				: LogicalType::Invalid();

			elem_exprs.reserve(static_cast<size_t>(list_length(arr->elements)));
			all_const_elems = true;
			ListCell *lc;
			foreach(lc, arr->elements)
			{
				::Node *raw_elem = static_cast<::Node *>(lfirst(lc));
				std::unique_ptr<yaap::Expression> ec;
				if (raw_elem != nullptr && IsA(raw_elem, Const) &&
					reinterpret_cast<Const *>(raw_elem)->constisnull &&
					target_elem_lt.IsValid())
				{
					ec = std::make_unique<yaap::BoundConstantExpression>(
						yaap::core::Value::Null(target_elem_lt));
				}
				else if (ace->elemexpr != nullptr)
				{
					struct ElemCaseArgGuard {
						std::vector<::Node *> &stack;
						ElemCaseArgGuard(std::vector<::Node *> &s, ::Node *arg) : stack(s)
						{
							stack.push_back(arg);
						}
						~ElemCaseArgGuard() { stack.pop_back(); }
					} guard(case_test_arg_stack_, raw_elem);
					ec = BindExpression(reinterpret_cast<::Node *>(ace->elemexpr));
					if (!ec || !is_null_preserving_coercion(is_null_preserving_coercion, ec.get()))
						throw yaap::UnsupportedQueryException(
							"Unsupported non-strict element coercion inside IN/ANY/ALL array");
				}
				else
				{
					ec = BindExpression(raw_elem);
				}
				if (!ec)
					throw yaap::UnsupportedQueryException("Failed to bind coerced ScalarArrayOpExpr element");
				if (ec->type != yaap::ExpressionType::BOUND_CONSTANT)
					all_const_elems = false;
				elem_exprs.push_back(std::move(ec));
			}
			expand_inline = true;
		}

		if (expand_inline)
		{
			if (elem_exprs.empty())
				return MakeTypedBoolConst(!saop->useOr);

			bool has_subquery = ExpressionContainsSubquery(lhs.get());
			for (const auto &ec : elem_exprs)
			{
				if (ExpressionContainsSubquery(ec.get()))
				{
					has_subquery = true;
					break;
				}
			}
			if (has_subquery)
			{
				const std::string deferred_name = "__deferred_saop:" + opname;
				BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
					NativeKernelId::kCopySlot, deferred_name, {}, LogicalType::Boolean());
				placeholder.bind_data.flags = saop->useOr ? 1u : 0u;
				placeholder.bind_data.i32 = static_cast<int32_t>(opfuncid);
				placeholder.bind_data.i64 = static_cast<int64_t>(saop->inputcollid);
				auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
					deferred_name, std::move(placeholder), LogicalType::Boolean());
				deferred->children.reserve(1 + elem_exprs.size());
				deferred->children.push_back(std::move(lhs));
				for (auto &ec : elem_exprs)
					deferred->children.push_back(std::move(ec));
				return deferred;
			}

			if (all_const_elems)
			{
				const yaap::BoundColumnRefExpression *base = nullptr;
				int prefix_len = 0;
				const bool det_coll =
					OidIsValid(saop->inputcollid) &&
					InvokePgKernelCall([&]() { return get_collation_isdeterministic(saop->inputcollid); });
				if (saop->useOr && opfuncid == F_TEXTEQ && det_coll &&
					GetDatabaseEncoding() == PG_UTF8 &&
					IsPrefixSliceExpr(lhs.get(), base, prefix_len) &&
					base->return_type.id == LogicalTypeId::VARCHAR &&
					base->return_type.SupportsByteHashEq())
				{
					bool prefix_ok = true;
					for (const auto &ec : elem_exprs)
					{
						const auto *c = static_cast<const yaap::BoundConstantExpression *>(ec.get());
						if (c->IsNull() ||
							c->Text().size() > static_cast<size_t>(std::numeric_limits<int>::max()) ||
							InvokePgKernelCall([&]() {
								return pg_mbstrlen_with_len(c->Text().data(), static_cast<int>(c->Text().size()));
							}) != prefix_len)
						{
							prefix_ok = false;
							break;
						}
					}
					if (prefix_ok)
					{
						auto disj = std::make_unique<yaap::BoundConjunctionExpression>(yaap::ConjunctionKind::OR);
						for (const auto &ec : elem_exprs)
						{
							const auto *c = static_cast<const yaap::BoundConstantExpression *>(ec.get());
							disj->children.push_back(BuildPrefixLikePredicate(*base, c->Text()));
						}
						return (disj->children.size() == 1) ? std::move(disj->children[0]) : std::move(disj);
					}
				}
			}

			return ExpandScalarArrayOp(
				std::move(lhs),
				std::move(elem_exprs),
				saop->useOr,
				opname,
				static_cast<uint32_t>(opfuncid),
				static_cast<uint32_t>(saop->inputcollid),
				type_registry_);
		}

		/* Dynamic RHS path (array column, $1 param, dynamic ArrayExpr, etc.) */
		auto rhs = BindExpression(rhs_node);
		if (!rhs)
			throw yaap::UnsupportedQueryException("Failed to bind ScalarArrayOpExpr array RHS");
		if (!lhs->return_type.IsValid() || !lhs->return_type.IsPassThroughSafe() ||
			!rhs->return_type.IsValid() || !rhs->return_type.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported ScalarArrayOpExpr operand type");

		const Oid arr_oid = SafeExprType(rhs_node);
		const Oid elem_oid = InvokePgKernelCall([&]() { return get_element_type(arr_oid); });
		if (!OidIsValid(elem_oid))
			throw yaap::UnsupportedQueryException("Unsupported non-array ScalarArrayOpExpr RHS");

		ScopedSysCacheTuple proc_tup =
			ScopedSysCacheTuple::Search1(PROCOID, ObjectIdGetDatum(opfuncid));
		if (!proc_tup.valid())
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr missing pg_proc entry");
		Form_pg_proc proc = reinterpret_cast<Form_pg_proc>(GETSTRUCT(proc_tup.get()));
		const bool is_srf = proc->proretset;
		const char provol = proc->provolatile;
		const char propar = proc->proparallel;
		const bool is_strict = proc->proisstrict;
		const int pronargs = proc->pronargs;
		proc_tup.Reset();

		if (is_srf || provol == PROVOLATILE_VOLATILE || propar != PROPARALLEL_SAFE || pronargs != 2)
			throw yaap::UnsupportedQueryException("ScalarArrayOpExpr operator proc not parallel-safe non-volatile binary");

		PgScalarArrayOpPayload payload{};
		std::memset(static_cast<void *>(&payload), 0, sizeof(payload));
		payload.magic = kPgHostScalarArrayOpMagic;
		payload.op_func_oid = static_cast<uint32_t>(opfuncid);
		payload.input_collid = static_cast<uint32_t>(saop->inputcollid);
		payload.elem_type_oid = static_cast<uint32_t>(elem_oid);
		payload.use_or = saop->useOr ? 1 : 0;
		payload.fn_strict = is_strict ? 1 : 0;
		payload.provolatile = static_cast<uint8_t>(provol);
		payload.lhs_codec = BuildColumnCodecSpec(lhs->return_type, type_registry_);
		payload.arr_codec = BuildColumnCodecSpec(rhs->return_type, type_registry_);

		uint8_t env_deps = yaap::core::kFuncEnvDepNone;
		if (OidIsValid(saop->inputcollid) &&
			saop->inputcollid != C_COLLATION_OID)
			env_deps |= yaap::core::kFuncEnvDepCollation;
		if (lhs->return_type.id == LogicalTypeId::TIMESTAMPTZ ||
			lhs->return_type.id == LogicalTypeId::TIMETZ)
			env_deps |= yaap::core::kFuncEnvDepTimezone;
		if (provol != PROVOLATILE_IMMUTABLE)
			env_deps |= yaap::core::kFuncEnvDepSessionGuc;

		const std::string fname = saop->useOr ? ("scalar_array_any:" + opname) : ("scalar_array_all:" + opname);
		BoundFunction bf;
		bf.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bf.native_kernel_id = NativeKernelId::kNone;
		bf.canonical_name = fname;
		bf.kernel_hash = yaap::core::Fnv1a64(fname);
		bf.signature.name = fname;
		bf.signature.return_type = LogicalType::Boolean();
		bf.signature.arg_types = {lhs->return_type, rhs->return_type};
		bf.properties.deterministic = (provol == PROVOLATILE_IMMUTABLE);
		bf.properties.default_null_behavior = false;
		bf.properties.can_throw_on_active_row = true;
		bf.properties.env_deps = env_deps;
		bf.properties.placement = yaap::core::ExecutionPlacement::ANY_WORKER;
		bf.host_payload.resize(sizeof(payload));
		std::memcpy(bf.host_payload.data(), &payload, sizeof(payload));

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(fname, std::move(bf), LogicalType::Boolean());
		fn->children.push_back(std::move(lhs));
		fn->children.push_back(std::move(rhs));
		return fn;
	}

	if (IsA(pg_expr, ArrayExpr))
	{
		ArrayExpr *arr = reinterpret_cast<ArrayExpr *>(pg_expr);
		if (arr->multidims)
			throw yaap::UnsupportedQueryException("Unsupported multidimensional ArrayExpr");

		const int n = list_length(arr->elements);
		bool all_const = true;
		std::vector<Const *> const_elems;
		const_elems.reserve(static_cast<size_t>(n));
		ListCell *lc;
		foreach(lc, arr->elements)
		{
			::Node *elem = static_cast<::Node *>(lfirst(lc));
			if (elem != nullptr && IsA(elem, RelabelType))
				elem = reinterpret_cast<::Node *>(reinterpret_cast<RelabelType *>(elem)->arg);
			if (elem == nullptr || !IsA(elem, Const))
			{
				all_const = false;
				break;
			}
			const_elems.push_back(reinterpret_cast<Const *>(elem));
		}

		int16 typlen = 0;
		bool typbyval = false;
		char typalign = 0;
		InvokePgKernelCall([&]() {
			get_typlenbyvalalign(arr->element_typeid, &typlen, &typbyval, &typalign);
		});

		if (all_const)
		{
			ScopedPallocPtr<Datum> datums(InvokePgKernelCall([&]() {
				return static_cast<Datum *>(palloc0(sizeof(Datum) * std::max(1, n)));
			}));
			ScopedPallocPtr<bool> nulls(InvokePgKernelCall([&]() {
				return static_cast<bool *>(palloc0(sizeof(bool) * std::max(1, n)));
			}));
			for (int i = 0; i < n; ++i)
			{
				datums.get()[i] = const_elems[static_cast<size_t>(i)]->constvalue;
				nulls.get()[i] = const_elems[static_cast<size_t>(i)]->constisnull;
			}
			int dim = n;
			int lbound = 1;
			ScopedPallocPtr<ArrayType> pg_arr(InvokePgKernelCall([&]() {
				return (n == 0)
					? construct_empty_array(arr->element_typeid)
					: construct_md_array(datums.get(), nulls.get(), 1, &dim, &lbound,
										 arr->element_typeid, typlen, typbyval, typalign);
			}));
			datums.Reset();
			nulls.Reset();
			return BindConstDatum(
				static_cast<uint32_t>(arr->array_typeid),
				-1,
				static_cast<uint32_t>(arr->array_collid),
				static_cast<uintptr_t>(PointerGetDatum(pg_arr.get())),
				false);
		}

		if (n > 255)
			throw yaap::UnsupportedQueryException("Unsupported ArrayExpr with > 255 elements");

		const TypeBindResult ret_bind = TypeBinder::BindType(
			static_cast<uint32_t>(arr->array_typeid),
			-1,
			static_cast<uint32_t>(arr->array_collid),
			type_registry_);
		const TypeBindResult elem_bind = TypeBinder::BindType(
			static_cast<uint32_t>(arr->element_typeid),
			-1,
			static_cast<uint32_t>(arr->array_collid),
			type_registry_);
		if (!ret_bind.logical_type.IsValid() || !ret_bind.logical_type.IsPassThroughSafe() ||
			!elem_bind.logical_type.IsValid() || !elem_bind.logical_type.IsPassThroughSafe())
			throw yaap::UnsupportedQueryException("Unsupported non-constant ArrayExpr type");

		std::vector<std::unique_ptr<yaap::Expression>> children;
		std::vector<LogicalType> arg_types;
		std::vector<PgColumnCodecSpec> arg_codecs;
		children.reserve(static_cast<size_t>(n));
		arg_types.reserve(static_cast<size_t>(n));
		arg_codecs.reserve(static_cast<size_t>(n));

		foreach(lc, arr->elements)
		{
			auto elem_expr = BindExpression(static_cast<::Node *>(lfirst(lc)));
			if (!elem_expr)
				throw yaap::UnsupportedQueryException("Failed to bind ArrayExpr element");
			elem_expr = CastOrAdoptType(std::move(elem_expr), elem_bind.logical_type, type_registry_);
			if (!elem_expr->return_type.IsValid() || !elem_expr->return_type.IsPassThroughSafe())
				throw yaap::UnsupportedQueryException("Unsupported ArrayExpr element type");
			arg_types.push_back(elem_expr->return_type);
			arg_codecs.push_back(BuildColumnCodecSpec(elem_expr->return_type, type_registry_));
			children.push_back(std::move(elem_expr));
		}

		PgArrayConstructPayloadHeader hdr{};
		std::memset(static_cast<void *>(&hdr), 0, sizeof(hdr));
		hdr.magic = kPgHostArrayConstructMagic;
		hdr.elem_type_oid = static_cast<uint32_t>(arr->element_typeid);
		hdr.array_type_oid = static_cast<uint32_t>(arr->array_typeid);
		hdr.n_elems = static_cast<uint16_t>(n);
		hdr.typlen = typlen;
		hdr.typbyval = typbyval ? 1 : 0;
		hdr.typalign = typalign;
		hdr.return_codec = ret_bind.codec;

		BoundFunction bf;
		bf.provider = yaap::core::FunctionProviderKind::HOST_ADAPTER;
		bf.native_kernel_id = NativeKernelId::kNone;
		bf.canonical_name = "array_construct";
		bf.kernel_hash = yaap::core::Fnv1a64("array_construct");
		bf.signature.name = "array_construct";
		bf.signature.return_type = ret_bind.logical_type;
		bf.signature.arg_types = std::move(arg_types);
		bf.properties.deterministic = true;
		bf.properties.default_null_behavior = false;
		bf.properties.can_throw_on_active_row = true;
		bf.properties.env_deps = yaap::core::kFuncEnvDepNone;
		bf.properties.placement = yaap::core::ExecutionPlacement::ANY_WORKER;
		bf.host_payload.resize(
			sizeof(PgArrayConstructPayloadHeader) +
			static_cast<size_t>(n) * sizeof(PgColumnCodecSpec));
		std::memcpy(bf.host_payload.data(), &hdr, sizeof(hdr));
		if (n > 0)
			std::memcpy(bf.host_payload.data() + sizeof(hdr),
						arg_codecs.data(),
						static_cast<size_t>(n) * sizeof(PgColumnCodecSpec));

		auto fn = std::make_unique<yaap::BoundFunctionExpression>(
			"array_construct", std::move(bf), ret_bind.logical_type);
		fn->children = std::move(children);
		return fn;
	}

	if (IsA(pg_expr, RowCompareExpr))
	{
		RowCompareExpr *rc = reinterpret_cast<RowCompareExpr *>(pg_expr);
		const int rc_cmptype = pg_yaap_compat_rowcompare_type(rc);
		if (rc_cmptype != PG_YAAP_COMPARE_LT && rc_cmptype != PG_YAAP_COMPARE_LE &&
			rc_cmptype != PG_YAAP_COMPARE_GT && rc_cmptype != PG_YAAP_COMPARE_GE)
			throw yaap::UnsupportedQueryException("Unsupported RowCompareExpr comparison type");
		const int n = list_length(rc->opnos);
		if (n <= 0 ||
			list_length(rc->largs) != n ||
			list_length(rc->rargs) != n ||
			list_length(rc->opfamilies) != n ||
			list_length(rc->inputcollids) != n)
			throw yaap::UnsupportedQueryException("Malformed RowCompareExpr argument lists");
		if (InvokePgKernelCall([rc]() {
				return PgExprContainsVolatileReadOnly(reinterpret_cast<const ::Node *>(rc));
			}))
			throw yaap::UnsupportedQueryException("Unsupported volatile expression in RowCompareExpr");

		std::vector<RowComparePairMeta> pairs;
		pairs.reserve(static_cast<size_t>(n));
		std::vector<std::unique_ptr<yaap::Expression>> largs;
		std::vector<std::unique_ptr<yaap::Expression>> rargs;
		largs.reserve(static_cast<size_t>(n));
		rargs.reserve(static_cast<size_t>(n));

		bool has_subquery = false;
		for (int i = 0; i < n; ++i)
		{
			const Oid opno = list_nth_oid(rc->opnos, i);
			const Oid opfamily = list_nth_oid(rc->opfamilies, i);
			const Oid inputcollid = list_nth_oid(rc->inputcollids, i);
			int strategy = 0;
			Oid lefttype = InvalidOid;
			Oid righttype = InvalidOid;
			InvokePgKernelCall([&]() {
				get_op_opfamily_properties(opno, opfamily, false, &strategy, &lefttype, &righttype);
			});

			RowComparePairMeta meta{};
			std::memset(static_cast<void *>(&meta), 0, sizeof(meta));
			meta.last_opno = static_cast<uint32_t>(opno);
			meta.last_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(opno); }));
			meta.input_collid = static_cast<uint32_t>(inputcollid);
			if (!OidIsValid(static_cast<Oid>(meta.last_func)))
				throw yaap::UnsupportedQueryException("RowCompareExpr missing pair opcode");

			if (i + 1 < n)
			{
				const Oid lt_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTLessStrategyNumber);
				});
				const Oid gt_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTGreaterStrategyNumber);
				});
				const Oid eq_op = InvokePgKernelCall([&]() {
					return get_opfamily_member(opfamily, lefttype, righttype, BTEqualStrategyNumber);
				});
				if (!OidIsValid(lt_op) || !OidIsValid(gt_op) || !OidIsValid(eq_op))
					throw yaap::UnsupportedQueryException("RowCompareExpr missing btree opfamily comparison operator");
				meta.lt_opno = static_cast<uint32_t>(lt_op);
				meta.lt_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(lt_op); }));
				meta.gt_opno = static_cast<uint32_t>(gt_op);
				meta.gt_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(gt_op); }));
				meta.eq_opno = static_cast<uint32_t>(eq_op);
				meta.eq_func = static_cast<uint32_t>(InvokePgKernelCall([&]() { return get_opcode(eq_op); }));
				if (!OidIsValid(static_cast<Oid>(meta.lt_func)) ||
					!OidIsValid(static_cast<Oid>(meta.gt_func)) ||
					!OidIsValid(static_cast<Oid>(meta.eq_func)))
					throw yaap::UnsupportedQueryException("RowCompareExpr missing btree pair proc");
			}
			pairs.push_back(meta);

			auto le = BindExpression(static_cast<::Node *>(list_nth(rc->largs, i)));
			auto re = BindExpression(static_cast<::Node *>(list_nth(rc->rargs, i)));
			if (!le || !re)
				throw yaap::UnsupportedQueryException("Failed to bind RowCompareExpr operand");
			if (ExpressionContainsSubquery(le.get()) || ExpressionContainsSubquery(re.get()))
				has_subquery = true;
			largs.push_back(std::move(le));
			rargs.push_back(std::move(re));
		}

		if (has_subquery)
		{
			BoundFunction placeholder = FunctionRegistry::Instance().MakeNativeBoundFunction(
				NativeKernelId::kCopySlot, "__deferred_row_compare", {}, LogicalType::Boolean());
			const int32_t cmptype_i32 = static_cast<int32_t>(rc_cmptype);
			const uint32_t n_u32 = static_cast<uint32_t>(n);
			placeholder.host_payload.resize(
				sizeof(cmptype_i32) + sizeof(n_u32) + pairs.size() * sizeof(RowComparePairMeta));
			std::memcpy(placeholder.host_payload.data(), &cmptype_i32, sizeof(cmptype_i32));
			std::memcpy(placeholder.host_payload.data() + sizeof(cmptype_i32), &n_u32, sizeof(n_u32));
			std::memcpy(placeholder.host_payload.data() + sizeof(cmptype_i32) + sizeof(n_u32),
						pairs.data(),
						pairs.size() * sizeof(RowComparePairMeta));
			auto deferred = std::make_unique<yaap::BoundFunctionExpression>(
				"__deferred_row_compare", std::move(placeholder), LogicalType::Boolean());
			deferred->children.reserve(static_cast<size_t>(n) * 2);
			for (int i = 0; i < n; ++i)
			{
				deferred->children.push_back(std::move(largs[static_cast<size_t>(i)]));
				deferred->children.push_back(std::move(rargs[static_cast<size_t>(i)]));
			}
			return deferred;
		}

		return ExpandRowCompareExpr(
			rc_cmptype, pairs, largs, rargs, type_registry_);
	}

	return nullptr;
}

}  // namespace yaap::postgres
