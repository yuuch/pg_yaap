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

/*
 * Plan A (Strategy 1) pre-execution check for bare NUMERIC columns (typmod < VARHDRSZ):
 * inspect pg_statistic MCV and histogram boundary samples in syscache.
 * - If any sample exceeds 128-bit fixed-point capacity (scale > 18 or
 *   max_int_digits + eff_scale > 38 or fails TryFastNumericToScaledWideInt),
 *   return false so QueryBinder throws UnsupportedQueryException and falls back
 *   to PostgreSQL's native arbitrary-precision numeric planner before execution.
 * - If all samples fit in 128-bit but require >3 fractional digits or exceed
 *   64-bit DECIMAL(18, 3), upgrade the column's fixed-point representation to
 *   128-bit Decimal(38, eff_scale).
 */
bool
InspectBareNumericRelAttrStats(Oid relid,
							   AttrNumber attnum,
							   bool inh,
							   bool &out_found_tuple,
							   int &io_max_int_digits,
							   int &io_max_scale,
							   bool &io_needs_wide128)
{
	out_found_tuple = false;
	if (!OidIsValid(relid) || attnum <= 0)
		return true;

	ScopedSysCacheTuple stat_tup = ScopedSysCacheTuple::Search3(
		STATRELATTINH,
		ObjectIdGetDatum(relid),
		Int16GetDatum(attnum),
		BoolGetDatum(inh));
	if (!stat_tup.valid())
		return true;
	out_found_tuple = true;

	auto inspect_datum = [&](Datum raw_d) -> bool {
		const struct varlena *raw_vl =
			reinterpret_cast<const struct varlena *>(DatumGetPointer(raw_d));
		if (raw_vl == nullptr)
			return true;
		struct varlena *packed = nullptr;
		if (VARATT_IS_EXTENDED(raw_vl))
		{
			packed = InvokePgKernelCall([&]() {
				return pg_detoast_datum_packed(const_cast<struct varlena *>(raw_vl));
			});
		}
		else
		{
			packed = const_cast<struct varlena *>(raw_vl);
		}
		struct PackedGuard {
			const struct varlena *raw;
			struct varlena *det;
			~PackedGuard()
			{
				if (det != nullptr && det != raw)
					InvokePgKernelCall([d = det]() { pfree(d); });
			}
		} guard{raw_vl, packed};

		if (PgNumericIsSpecial(packed))
			return true;

		const int dscale = PgNumericDscale(packed);
		const int ndigits = PgNumericNDigits(packed);
		const int weight = PgNumericWeight(packed);
		const char *digits_bytes = PgNumericDigitsBytes(packed);

		int actual_scale = std::max(0, dscale);
		int int_digits = 0;
		if (ndigits > 0)
		{
			if (weight >= 0)
			{
				const int16 d0 = PgNumericDigitAt(digits_bytes, 0);
				const int lead = (d0 >= 1000) ? 4 : (d0 >= 100 ? 3 : (d0 >= 10 ? 2 : 1));
				int_digits = lead + weight * kPgNumericDecDigits;
			}
			for (int i = std::max(0, weight + 1); i < ndigits; ++i)
			{
				const int16 dg = PgNumericDigitAt(digits_bytes, i);
				if (dg <= 0)
					continue;
				int trim = 0;
				if (dg % 1000 == 0) trim = 3;
				else if (dg % 100 == 0) trim = 2;
				else if (dg % 10 == 0) trim = 1;
				const int pos_scale = (i - weight) * kPgNumericDecDigits - trim;
				if (pos_scale > actual_scale)
					actual_scale = pos_scale;
			}
		}

		if (actual_scale > 18 || int_digits > 38)
			return false;

		const int cand_scale = std::max(
			yaap::core::kDefaultNumericScale,
			std::max(io_max_scale, actual_scale));
		if (int_digits + cand_scale > 38)
			return false;

		yaap::core::NumericWideInt wide_val = 0;
		if (!TryFastNumericToScaledWideInt(PointerGetDatum(packed), cand_scale, &wide_val))
			return false;

		int64_t i64_val = 0;
		if (actual_scale > yaap::core::kDefaultNumericScale ||
			!TryFastNumericToScaledInt64(
				PointerGetDatum(packed), yaap::core::kDefaultNumericScale, &i64_val))
		{
			io_needs_wide128 = true;
		}
		if (int_digits > io_max_int_digits)
			io_max_int_digits = int_digits;
		if (actual_scale > io_max_scale)
			io_max_scale = actual_scale;
		return true;
	};

	const int kinds[2] = {STATISTIC_KIND_MCV, STATISTIC_KIND_HISTOGRAM};
	for (int kind : kinds)
	{
		AttStatsSlot sslot{};
		const bool has_slot = InvokePgKernelCall([&]() {
			return get_attstatsslot(&sslot, stat_tup.get(), kind, InvalidOid, ATTSTATSSLOT_VALUES);
		});
		if (!has_slot)
			continue;
		struct SlotGuard {
			AttStatsSlot *s;
			~SlotGuard() { InvokePgKernelCall([p = s]() { free_attstatsslot(p); }); }
		} slot_guard{&sslot};

		for (int i = 0; i < sslot.nvalues; ++i)
		{
			if (!inspect_datum(sslot.values[i]))
				return false;
		}
	}
	return (io_max_int_digits + std::max(yaap::core::kDefaultNumericScale, io_max_scale)) <= 38;
}

}  // namespace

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
			if (!OidIsValid(rte->relid))
				throw yaap::UnsupportedQueryException("Unsupported relation RTE without valid relid");

			ScopedRelation rel_guard = ScopedRelation::Open(rte->relid, NoLock);
			Relation rel = rel_guard.get();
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
							PartitionDesc partdesc = InvokePgKernelCall([&]() {
								return RelationGetPartitionDesc(cur, /*omit_detached=*/true);
							});
							if (partdesc == nullptr)
								return;
							for (int p = 0; p < partdesc->nparts; ++p)
							{
								const Oid child_oid = partdesc->oids[p];
								ScopedRelation child_guard = ScopedRelation::Open(child_oid, AccessShareLock);
								Relation child_rel = child_guard.get();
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
					ScopedPgList inh_guard(InvokePgKernelCall([&]() {
						return find_all_inheritors(rte->relid, AccessShareLock, NULL);
					}));
					ListCell *ilc;
					foreach(ilc, inh_guard.get())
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
					ScopedRelation leaf_guard = ScopedRelation::Open(leaf_oid, NoLock);
					Relation leaf = leaf_guard.get();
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
					InvokePgKernelCall([&]() {
						estimate_rel_size(leaf, nullptr, &leaf_pages, &leaf_tuples, &leaf_allvis);
					});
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
				const RTEPermissionInfo *perminfo = nullptr;
				if (rte->perminfoindex > 0 &&
					rteperminfos_ != nullptr &&
					static_cast<int>(rte->perminfoindex) <= list_length(rteperminfos_))
				{
					perminfo = list_nth_node(
						RTEPermissionInfo,
						rteperminfos_,
						static_cast<int>(rte->perminfoindex) - 1);
				}
				const bool check_all_cols =
					(perminfo == nullptr) ||
					bms_is_member(InvalidAttrNumber - FirstLowInvalidHeapAttributeNumber,
								  perminfo->selectedCols);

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
							{
								type_info.logical_type = res.logical_type;
								const bool col_selected =
									check_all_cols ||
									bms_is_member(attr->attnum - FirstLowInvalidHeapAttributeNumber,
												  perminfo->selectedCols);
								if (col_selected &&
									type_info.logical_type.id == yaap::core::LogicalTypeId::DECIMAL &&
									type_info.logical_type.IsUnconstrainedDecimal())
								{
									bool found_parent_stats = false;
									int max_int_digits = 0;
									int max_scale = yaap::core::kDefaultNumericScale;
									bool needs_wide128 = false;
									if (!InspectBareNumericRelAttrStats(
											rte->relid, attr->attnum, is_multi_rel,
											found_parent_stats, max_int_digits, max_scale, needs_wide128))
									{
										throw yaap::UnsupportedQueryException(
											"Bare NUMERIC column exceeds 128-bit decimal bounds in pg_statistic");
									}
									if (is_multi_rel && !found_parent_stats)
									{
										for (const auto &leaf_spec : multi_rel_leaves)
										{
											if (idx < leaf_spec.parent_to_leaf_attno.size() &&
												leaf_spec.parent_to_leaf_attno[idx] > 0)
											{
												bool found_leaf = false;
												if (!InspectBareNumericRelAttrStats(
														static_cast<Oid>(leaf_spec.relid),
														leaf_spec.parent_to_leaf_attno[idx],
														false,
														found_leaf,
														max_int_digits,
														max_scale,
														needs_wide128))
												{
													throw yaap::UnsupportedQueryException(
														"Partitioned bare NUMERIC column exceeds 128-bit decimal bounds in pg_statistic");
												}
											}
										}
									}
									if (needs_wide128)
									{
										const int8_t eff_scale = static_cast<int8_t>(
											std::max(yaap::core::kDefaultNumericScale, max_scale));
										LogicalType wide_lt = LogicalType::Decimal(38, eff_scale);
										wide_lt.flags |= yaap::core::kFlagUnconstrainedDecimal;
										type_info.logical_type = wide_lt;
									}
								}
							}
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
				::Node *pct_node = InvokePgKernelCall([&]() {
					return eval_const_expressions(nullptr, static_cast<::Node *>(linitial(tsc->args)));
				});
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
					::Node *rep_node = InvokePgKernelCall([&]() {
						return eval_const_expressions(nullptr, reinterpret_cast<::Node *>(tsc->repeatable));
					});
					if (rep_node == nullptr || !IsA(rep_node, Const))
						throw yaap::UnsupportedQueryException("Non-constant TABLESAMPLE REPEATABLE seed");
					auto *rep_const = reinterpret_cast<Const *>(rep_node);
					if (rep_const->constisnull || rep_const->consttype != FLOAT8OID)
						throw yaap::UnsupportedQueryException("Unsupported or NULL TABLESAMPLE REPEATABLE seed");
					spec.has_repeat_seed = true;
					spec.repeat_seed = InvokePgKernelCall([&]() {
						return DatumGetUInt32(DirectFunctionCall1(hashfloat8, rep_const->constvalue));
					});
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
			if (InvokePgKernelCall([&]() { return type_is_collatable(col_oid); }) && !OidIsValid(col_coll))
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
		if (InvokePgKernelCall([&]() { return type_is_collatable(col_oid); }) && !OidIsValid(col_coll))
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


}  // namespace yaap::postgres
