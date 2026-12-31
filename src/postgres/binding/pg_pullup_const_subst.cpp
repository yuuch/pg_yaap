#include "postgres/compat/pg_compat.h"
#include "postgres/binding/pg_const_fold_probe.hpp"
#include "postgres/binding/query_binder_internal.hpp"
#include "postgres/compat/pg_yaap_guc.h"

namespace yaap::postgres {

using namespace binder_detail;

/*
 * Bind-time pulled-up subquery constant substitution.
 *
 * The planner hook binds the raw parse tree before the host planner
 * preprocesses it (constant folding and subquery pull-up). Substituting
 * provably immutable constants from non-nullable simple FROM subqueries at
 * bind time is a host front-end boundary responsibility for two reasons:
 *   1. Dead-branch pruning for the documented Invariant #8 ACL exemption:
 *      provably-unevaluated BoolExpr / CaseExpr / CoalesceExpr / NullIfExpr
 *      branches are pruned before permission flattening, so only references
 *      the query can actually execute are ACL-checked (e.g. an unprivileged
 *      role reading pg_subscription inside a dead branch stays invisible,
 *      matching the host's observable outcome; a dead branch never reads
 *      data). See AGENTS.md Invariant #8 before changing this.
 *   2. Host-adapter constant folding: immutable host C functions over
 *      EXTERNAL types (ranges, geometric types, jsonb) can only be folded
 *      here — the zero-PG-header optimizer cannot call them.
 */

void
QueryBinder::PruneNullablePulledUpConsts()
{
	for (auto it = pulled_up_rte_consts_.begin(); it != pulled_up_rte_consts_.end(); )
	{
		if (IsNullableRtIndex(it->first.first))
			it = pulled_up_rte_consts_.erase(it);
		else
			++it;
	}
}

void
QueryBinder::CollectPulledUpSubqueryConsts(int rtindex,
										   const ::Query *subq,
										   const QueryBinder &child_binder)
{
	if (binding_setop_leaf_ || has_grouping_sets_ ||
		rtindex <= 0 || subq == nullptr || IsNullableRtIndex(rtindex))
		return;
	if (subq->commandType != CMD_SELECT ||
		subq->setOperations != nullptr ||
		subq->hasAggs ||
		subq->hasWindowFuncs ||
		subq->hasTargetSRFs ||
		subq->hasModifyingCTE ||
		subq->hasForUpdate ||
		subq->hasRowSecurity ||
		pg_yaap_compat_query_has_group_rte(subq) ||
		subq->rowMarks != NIL ||
		subq->groupClause != NIL ||
		subq->groupingSets != NIL ||
		subq->havingQual != nullptr ||
		subq->windowClause != NIL ||
		subq->distinctClause != NIL ||
		subq->limitOffset != nullptr ||
		subq->limitCount != nullptr ||
		subq->cteList != NIL ||
		subq->jointree == nullptr)
	{
		return;
	}
	if (subq->jointree->fromlist == NIL)
	{
		if (subq->jointree->quals != nullptr)
			return;
		const bool has_vol = InvokePgKernelCall([subq]() {
			return PgExprContainsVolatileReadOnly(reinterpret_cast<const ::Node *>(subq->targetList));
		});
		if (has_vol)
			return;
	}

	const bool allow_scale_round = (pg_yaap_numeric_mode != YAAP_NUMERIC_STRICT);
	ListCell *lc = nullptr;
	foreach(lc, subq->targetList)
	{
		const auto *te = static_cast<const ::TargetEntry *>(lfirst(lc));
		if (te == nullptr || te->resjunk || te->resno <= 0 || te->expr == nullptr)
			continue;
		::Node *expr = child_binder.SubstitutePulledUpConsts(
			const_cast<::Node *>(reinterpret_cast<const ::Node *>(te->expr)));
		int budget = 64;
		if (!PgNodeIsImmutableConstTree(
				expr, /*allow_builtin_stable=*/false, 0, &budget))
		{
			continue;
		}
		if (IsA(expr, Const))
		{
			::Const *copied = InvokePgKernelCall([expr]() {
				return static_cast<::Const *>(copyObjectImpl(expr));
			});
			pulled_up_rte_consts_[{rtindex, static_cast<int>(te->resno)}] = copied;
			continue;
		}
		const FoldedPgConstCopy folded = FoldAndCopyConstNodeInPgTry(
			expr, allow_scale_round, /*allow_builtin_stable=*/false, allow_scale_round);
		ScopedCopiedDatum datum_guard{folded.datum, !folded.isnull && !folded.byval};
		if (!folded.eval_ok || !folded.fits_128 || !folded.got_const)
			continue;
		::Const *con = InvokePgKernelCall([&]() -> ::Const * {
			int16 typlen = 0;
			bool typbyval = false;
			get_typlenbyval(folded.type, &typlen, &typbyval);
			Datum d = (!folded.isnull && !typbyval)
				? datumCopy(folded.datum, typbyval, typlen)
				: folded.datum;
			return makeConst(
				folded.type, folded.typmod, folded.coll, typlen, d, folded.isnull, typbyval);
		});
		pulled_up_rte_consts_[{rtindex, static_cast<int>(te->resno)}] = con;
	}
}

::Node *
QueryBinder::SubstitutePulledUpConsts(::Node *pg_expr) const
{
	if (pg_expr == nullptr)
		return nullptr;

	bool any_consts = false;
	for (const QueryBinder *cur = this; cur != nullptr; cur = cur->parent_)
	{
		if (!cur->pulled_up_rte_consts_.empty())
		{
			any_consts = true;
			break;
		}
	}
	if (!any_consts)
		return pg_expr;

	struct SubstCtx {
		const QueryBinder *binder = nullptr;
		const ::Const *
		Lookup(const ::Var *v) const
		{
			if (v == nullptr || v->varattno <= 0 || pg_yaap_compat_var_has_nullingrels(v))
				return nullptr;
			const QueryBinder *owner = binder;
			for (Index sup = 0; sup < v->varlevelsup; ++sup)
			{
				if (owner == nullptr)
					return nullptr;
				owner = owner->parent_;
			}
			if (owner == nullptr || owner->IsNullableRtIndex(v->varno))
				return nullptr;
			auto it = owner->pulled_up_rte_consts_.find({v->varno, static_cast<int>(v->varattno)});
			return (it != owner->pulled_up_rte_consts_.end()) ? it->second : nullptr;
		}
		static bool
		HasMatchWalker(::Node *node, void *context)
		{
			if (node == nullptr || IsA(node, Query))
				return false;
			const auto *ctx = static_cast<const SubstCtx *>(context);
			if (IsA(node, Var))
				return ctx->Lookup(reinterpret_cast<const ::Var *>(node)) != nullptr;
			return PG_YAAP_EXPR_TREE_WALKER(node, HasMatchWalker, context);
		}
		static ::Node *
		Mutator(::Node *node, void *context)
		{
			if (node == nullptr || IsA(node, Query))
				return node;
			const auto *ctx = static_cast<const SubstCtx *>(context);
			if (IsA(node, Var))
			{
				const auto *v = reinterpret_cast<const ::Var *>(node);
				if (const ::Const *con = ctx->Lookup(v))
				{
					auto *copied = static_cast<::Const *>(copyObjectImpl(con));
					if (v->vartype != copied->consttype ||
						v->vartypmod != copied->consttypmod ||
						v->varcollid != copied->constcollid)
					{
						return reinterpret_cast<::Node *>(makeRelabelType(
							reinterpret_cast<::Expr *>(copied),
							v->vartype,
							v->vartypmod,
							v->varcollid,
							COERCE_IMPLICIT_CAST));
					}
					return reinterpret_cast<::Node *>(copied);
				}
				return node;
			}
			return PG_YAAP_EXPR_TREE_MUTATOR(node, Mutator, context);
		}
	} ctx{this};

	return InvokePgKernelCall([&]() -> ::Node * {
		if (!SubstCtx::HasMatchWalker(pg_expr, &ctx))
			return pg_expr;
		return SubstCtx::Mutator(pg_expr, &ctx);
	});
}

}  // namespace yaap::postgres
