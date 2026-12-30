extern "C" {
#include "postgres.h"
#include "access/heapam.h"
#include "access/htup_details.h"
#include "access/relation.h"
#include "access/table.h"
#include "postgres/compat/pg_scan_compat.h"
#include "access/tableam.h"
#include "catalog/pg_am_d.h"
#include "storage/bufmgr.h"
#include "utils/snapmgr.h"
#include "catalog/pg_index.h"
#include "catalog/pg_statistic.h"
#include "catalog/pg_type_d.h"
#include "fmgr.h"
#include "optimizer/plancat.h"
#include "utils/array.h"
#include "utils/builtins.h"
#include "utils/date.h"
#include "utils/datum.h"
#include "utils/lsyscache.h"
#include "utils/numeric.h"
#include "utils/rel.h"
#include "utils/syscache.h"
#include "utils/timestamp.h"
}

#include "postgres/catalog/pg_stats_provider.hpp"
#include "postgres/compat/pg_catalog_raii.hpp"
#include "postgres/types/pg_numeric_layout.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

namespace yaap::postgres {

namespace {

struct PgColumnCatalogStats {
	Oid type_oid = InvalidOid;
	Oid base_type_oid = InvalidOid;
	Oid collation_oid = InvalidOid;
	Oid equality_op = InvalidOid;
	Oid sort_op = InvalidOid;
	int16 type_len = 0;
	bool type_by_val = false;
	double mcv_total_frequency = 0.0;
	std::vector<Datum> mcv_values;
	std::vector<double> mcv_frequencies;
	std::vector<Datum> histogram_bounds;
	/* C++-owned copies of pass-by-reference MCV/histogram Datums, decoupled from PG MemoryContext. */
	std::vector<std::unique_ptr<std::max_align_t[]>> owned_datum_buffers;
};

struct ExtractedStatsSlot {
	Oid valuetype = InvalidOid;
	Oid stacoll = InvalidOid;
	Oid staop = InvalidOid;
	int16 typlen = 0;
	bool typbyval = false;
	std::vector<Datum> values;
	std::vector<double> numbers;
	std::vector<std::unique_ptr<std::max_align_t[]>> owned_buffers;
};

inline size_t
ClampCard(double value, size_t upper_bound)
{
	if (value <= 0.0)
		return 0;
	auto rounded = static_cast<size_t>(std::ceil(value));
	if (upper_bound != 0)
		rounded = std::min(rounded, upper_bound);
	return std::max<size_t>(rounded, 1);
}

size_t
DistinctFromPG(double stadistinct, size_t cardinality)
{
	if (cardinality == 0)
		return 0;
	if (stadistinct > 0.0)
		return ClampCard(stadistinct, cardinality);
	if (stadistinct < 0.0)
		return ClampCard(std::abs(stadistinct) * static_cast<double>(cardinality), cardinality);
	return cardinality;
}

void
QueryPgRelSize(Relation rel, BlockNumber &pages, double &reltuples)
{
	pages = 0;
	reltuples = 0.0;
	double allvisfrac = 0.0;
	if (rel != nullptr)
		InvokePgKernelCall([&]() { estimate_rel_size(rel, nullptr, &pages, &reltuples, &allvisfrac); });
}

size_t
EstimateBaseRelationCardinalityImpl(Relation rel, size_t fallback)
{
	if (rel == nullptr)
		return fallback;
	BlockNumber pages = 0;
	double reltuples = 0.0;
	QueryPgRelSize(rel, pages, reltuples);
	if (reltuples <= 0.0)
		return fallback;
	return std::max<size_t>(1, static_cast<size_t>(std::ceil(reltuples)));
}

double
SumFrequencies(const std::vector<double> &numbers)
{
	double total = 0.0;
	for (double number : numbers)
		total += number;
	return total;
}

bool
ConvertConstantToDatum(const yaap::BoundConstantExpression *constant, Oid target_type, Datum &value)
{
	if (!constant || constant->IsNull() || !OidIsValid(target_type))
		return false;

	const char *volatile cstr = constant->Text().c_str();
	MemoryContext volatile saved_mcxt = CurrentMemoryContext;
	ErrorData *volatile fatal_edata = nullptr;
	bool volatile fatal_err = false;
	int volatile fatal_sqlstate = ERRCODE_OUT_OF_MEMORY;
	Datum volatile parsed = 0;
	bool volatile ok = false;
	PG_TRY();
	{
		Oid input_func = InvalidOid;
		Oid ioparam = InvalidOid;
		getTypeInputInfo(target_type, &input_func, &ioparam);
		parsed = OidInputFunctionCall(input_func, const_cast<char *>(cstr), ioparam, -1);
		ok = true;
	}
	PG_CATCH();
	{
		const int err = geterrcode();
		if (err == ERRCODE_QUERY_CANCELED ||
			err == ERRCODE_ADMIN_SHUTDOWN ||
			err == ERRCODE_OUT_OF_MEMORY)
		{
			fatal_err = true;
			fatal_sqlstate = err;
			fatal_edata = CaptureErrorDataInOwnContext();
		}
		MemoryContextSwitchTo(saved_mcxt);
		FlushErrorState();
		ok = false;
	}
	PG_END_TRY();
	if (fatal_edata != nullptr)
		throw PgKernelErrorException(fatal_edata);
	if (fatal_err)
		throw YaapPgError(
			fatal_sqlstate != 0 ? fatal_sqlstate : ERRCODE_OUT_OF_MEMORY,
			"pg_yaap: out of memory while capturing PostgreSQL error");
	if (!ok)
		return false;
	value = parsed;
	return true;
}

bool
CompareDatums(Datum left, Datum right, Oid opno, Oid collation)
{
	if (!OidIsValid(opno))
		return false;
	return InvokePgKernelCall([&]() {
		FmgrInfo cmp;
		fmgr_info(get_opcode(opno), &cmp);
		return DatumGetBool(FunctionCall2Coll(&cmp, collation, left, right));
	});
}

bool
DatumEquals(Datum left, Datum right, bool typbyval, int16 typlen)
{
	return InvokePgKernelCall([&]() { return datumIsEqual(left, right, typbyval, typlen); });
}

bool
DatumToScalarDouble(Datum value, Oid type_oid, double &out)
{
	switch (type_oid)
	{
		case DATEOID:      out = static_cast<double>(DatumGetDateADT(value)); return true;
		case TIMESTAMPOID: out = static_cast<double>(DatumGetTimestamp(value)); return true;
		case TIMESTAMPTZOID: out = static_cast<double>(DatumGetTimestampTz(value)); return true;
		case INT2OID:      out = static_cast<double>(DatumGetInt16(value)); return true;
		case INT4OID:      out = static_cast<double>(DatumGetInt32(value)); return true;
		case INT8OID:      out = static_cast<double>(DatumGetInt64(value)); return true;
		case OIDOID:       out = static_cast<double>(DatumGetObjectId(value)); return true;
		case FLOAT4OID:    out = static_cast<double>(DatumGetFloat4(value)); return std::isfinite(out);
		case FLOAT8OID:    out = DatumGetFloat8(value); return std::isfinite(out);
		case NUMERICOID:
		{
			double volatile converted = 0.0;
			bool volatile ok = false;
			MemoryContext volatile saved_mcxt = CurrentMemoryContext;
			ErrorData *volatile fatal_edata = nullptr;
			bool volatile fatal_err = false;
			int volatile fatal_sqlstate = ERRCODE_OUT_OF_MEMORY;
			PG_TRY();
			{
				converted = DatumGetFloat8(DirectFunctionCall1(numeric_float8, value));
				ok = std::isfinite(converted) != 0;
			}
			PG_CATCH();
			{
				const int err = geterrcode();
				if (err == ERRCODE_QUERY_CANCELED ||
					err == ERRCODE_ADMIN_SHUTDOWN ||
					err == ERRCODE_OUT_OF_MEMORY)
				{
					fatal_err = true;
					fatal_sqlstate = err;
					fatal_edata = CaptureErrorDataInOwnContext();
				}
				MemoryContextSwitchTo(saved_mcxt);
				FlushErrorState();
				ok = false;
			}
			PG_END_TRY();
			if (fatal_edata != nullptr)
				throw PgKernelErrorException(fatal_edata);
			if (fatal_err)
				throw YaapPgError(
					fatal_sqlstate != 0 ? fatal_sqlstate : ERRCODE_OUT_OF_MEMORY,
					"pg_yaap: out of memory while capturing PostgreSQL error");
			if (ok)
				out = converted;
			return ok;
		}
		default:
			return false;
	}
}

bool
DatumEqualsForColumn(const PgColumnCatalogStats &pg, Datum left, Datum right)
{
	if (OidIsValid(pg.equality_op))
		return CompareDatums(left, right, pg.equality_op, pg.collation_oid);
	const Oid eff_type_oid = OidIsValid(pg.base_type_oid) ? pg.base_type_oid : pg.type_oid;
	if (eff_type_oid == BPCHAROID)
	{
		return InvokePgKernelCall([&]() {
			return DatumGetBool(DirectFunctionCall2Coll(bpchareq, pg.collation_oid, left, right));
		});
	}
	return DatumEquals(left, right, pg.type_by_val, pg.type_len);
}

bool
EstimateHistogramCdf(const PgColumnCatalogStats &pg, Datum target, double &out_cdf)
{
	const size_t n = pg.histogram_bounds.size();
	if (n < 2 || !OidIsValid(pg.sort_op))
		return false;
	const Oid eff_type_oid = OidIsValid(pg.base_type_oid) ? pg.base_type_oid : pg.type_oid;
	double dummy = 0.0;
	if (!DatumToScalarDouble(target, eff_type_oid, dummy))
		return false;
	if (DatumEqualsForColumn(pg, target, pg.histogram_bounds.front()) ||
		CompareDatums(target, pg.histogram_bounds.front(), pg.sort_op, pg.collation_oid))
	{
		out_cdf = 0.0;
		return true;
	}
	if (DatumEqualsForColumn(pg, target, pg.histogram_bounds.back()) ||
		CompareDatums(pg.histogram_bounds.back(), target, pg.sort_op, pg.collation_oid))
	{
		out_cdf = 1.0;
		return true;
	}

	size_t lo = 0;
	size_t hi = n - 1;
	while (lo + 1 < hi)
	{
		const size_t mid = lo + (hi - lo) / 2;
		if (CompareDatums(target, pg.histogram_bounds[mid], pg.sort_op, pg.collation_oid))
			hi = mid;
		else
			lo = mid;
	}

	double lo_val = 0.0;
	double hi_val = 0.0;
	double target_val = 0.0;
	if (!DatumToScalarDouble(pg.histogram_bounds[lo], eff_type_oid, lo_val) ||
		!DatumToScalarDouble(pg.histogram_bounds[lo + 1], eff_type_oid, hi_val) ||
		!DatumToScalarDouble(target, eff_type_oid, target_val))
		return false;

	const double frac = (hi_val > lo_val)
		? std::clamp((target_val - lo_val) / (hi_val - lo_val), 0.0, 1.0)
		: 0.5;
	out_cdf = std::clamp((static_cast<double>(lo) + frac) / static_cast<double>(n - 1), 0.0, 1.0);
	return true;
}

bool
DatumSatisfiesComparison(Datum value,
						 Datum constant,
						 const std::string &op_name,
						 const PgColumnCatalogStats &pg)
{
	const bool equal = DatumEqualsForColumn(pg, value, constant);
	if (op_name == "=")
		return equal;
	if (!OidIsValid(pg.sort_op))
		return false;
	const bool value_lt_const = CompareDatums(value, constant, pg.sort_op, pg.collation_oid);
	const bool const_lt_value = CompareDatums(constant, value, pg.sort_op, pg.collation_oid);
	if (op_name == "<") return value_lt_const;
	if (op_name == "<=") return value_lt_const || equal;
	if (op_name == ">") return const_lt_value;
	if (op_name == ">=") return const_lt_value || equal;
	return false;
}

bool
LoadStatsSlot(HeapTuple statstuple, int reqkind, Oid reqop, int flags, ExtractedStatsSlot &out)
{
	AttStatsSlot slot{};
	if (!InvokePgKernelCall([&]() { return get_attstatsslot(&slot, statstuple, reqkind, reqop, flags); }))
		return false;

	struct ScopedAttStatsSlot {
		AttStatsSlot *s = nullptr;
		~ScopedAttStatsSlot() noexcept
		{
			if (s != nullptr)
				InvokePgCleanupNoThrow([p = s]() { free_attstatsslot(p); });
		}
	} slot_guard{&slot};

	out.valuetype = slot.valuetype;
	out.stacoll = slot.stacoll;
	out.staop = slot.staop;
	InvokePgKernelCall([&]() { get_typlenbyval(slot.valuetype, &out.typlen, &out.typbyval); });

	if (flags & ATTSTATSSLOT_VALUES)
	{
		out.values.reserve(slot.nvalues);
		if (!out.typbyval)
			out.owned_buffers.reserve(slot.nvalues);
		for (int i = 0; i < slot.nvalues; ++i)
		{
			if (out.typbyval)
			{
				out.values.push_back(slot.values[i]);
			}
			else
			{
				const Size sz = InvokePgKernelCall([&]() {
					return datumGetSize(slot.values[i], false, out.typlen);
				});
				const size_t nwords = std::max<size_t>(1, (static_cast<size_t>(sz) + sizeof(std::max_align_t) - 1) / sizeof(std::max_align_t));
				auto buf = std::make_unique<std::max_align_t[]>(nwords);
				if (sz > 0)
					std::memcpy(buf.get(), DatumGetPointer(slot.values[i]), static_cast<size_t>(sz));
				out.values.push_back(PointerGetDatum(buf.get()));
				out.owned_buffers.push_back(std::move(buf));
			}
		}
	}
	if (flags & ATTSTATSSLOT_NUMBERS)
	{
		out.numbers.reserve(slot.nnumbers);
		for (int i = 0; i < slot.nnumbers; ++i)
			out.numbers.push_back(slot.numbers[i]);
	}
	return true;
}

double
EstimateEqualitySel(const yaap::ColumnStats &column,
					const PgColumnCatalogStats &pg,
					const yaap::BoundConstantExpression *constant)
{
	Datum const_datum = 0;
	if (!ConvertConstantToDatum(constant, pg.type_oid, const_datum))
		return -1.0;

	for (size_t i = 0; i < pg.mcv_values.size() && i < pg.mcv_frequencies.size(); ++i)
	{
		if (DatumEqualsForColumn(pg, pg.mcv_values[i], const_datum))
			return pg.mcv_frequencies[i];
	}

	const double non_null = std::max(0.0, 1.0 - column.null_fraction);
	const double non_mcv = std::max(0.0, non_null - pg.mcv_total_frequency);
	size_t other_distinct = 0;
	if (column.distinct.distinct_count > pg.mcv_values.size())
		other_distinct = column.distinct.distinct_count - pg.mcv_values.size();
	if (other_distinct == 0)
		other_distinct = 1;
	const double sel = non_mcv / static_cast<double>(other_distinct);
	return std::max(sel, 1e-6);
}

double
EstimateRangeSel(const yaap::ColumnStats &column,
				 const PgColumnCatalogStats &pg,
				 const yaap::BoundConstantExpression *constant,
				 const std::string &op_name)
{
	if (pg.histogram_bounds.empty())
		return -1.0;
	Datum const_datum = 0;
	if (!ConvertConstantToDatum(constant, pg.type_oid, const_datum))
		return -1.0;
	if (!OidIsValid(pg.sort_op))
		return -1.0;

	double histogram_fraction = 0.0;
	bool used_cdf = false;
	double cdf = 0.0;
	if (EstimateHistogramCdf(pg, const_datum, cdf))
	{
		histogram_fraction = (op_name == "<" || op_name == "<=") ? cdf : (1.0 - cdf);
		used_cdf = true;
	}
	if (!used_cdf)
	{
		for (Datum bound : pg.histogram_bounds)
		{
			const bool equal = DatumEqualsForColumn(pg, bound, const_datum);
			const bool bound_lt_const = CompareDatums(bound, const_datum, pg.sort_op, pg.collation_oid);
			const bool const_lt_bound = CompareDatums(const_datum, bound, pg.sort_op, pg.collation_oid);
			bool satisfies = false;
			if (op_name == "<") satisfies = bound_lt_const;
			else if (op_name == "<=") satisfies = bound_lt_const || equal;
			else if (op_name == ">") satisfies = const_lt_bound;
			else if (op_name == ">=") satisfies = const_lt_bound || equal;
			if (satisfies)
				histogram_fraction += 1.0;
		}
		histogram_fraction /= static_cast<double>(pg.histogram_bounds.size());
	}

	const double non_null = std::max(0.0, 1.0 - column.null_fraction);
	const double non_mcv = std::max(0.0, non_null - pg.mcv_total_frequency);
	double mcv_fraction = 0.0;
	for (size_t i = 0; i < pg.mcv_values.size() && i < pg.mcv_frequencies.size(); ++i)
	{
		Datum mcv = pg.mcv_values[i];
		const bool equal = DatumEqualsForColumn(pg, mcv, const_datum);
		const bool mcv_lt_const = CompareDatums(mcv, const_datum, pg.sort_op, pg.collation_oid);
		const bool const_lt_mcv = CompareDatums(const_datum, mcv, pg.sort_op, pg.collation_oid);
		bool satisfies = false;
		if (op_name == "<") satisfies = mcv_lt_const;
		else if (op_name == "<=") satisfies = mcv_lt_const || equal;
		else if (op_name == ">") satisfies = const_lt_mcv;
		else if (op_name == ">=") satisfies = const_lt_mcv || equal;
		if (satisfies)
			mcv_fraction += pg.mcv_frequencies[i];
	}
	return std::clamp(mcv_fraction + histogram_fraction * non_mcv, 0.0, 1.0);
}

}  // namespace

bool
PgStatsProvider::PopulateGetStats(const yaap::LogicalGet &get, yaap::BaseRelationStats &out_stats) const
{
	if (get.relid == 0)
		return false;
	ScopedRelation rel_guard = ScopedRelation::FromRelcache(static_cast<Oid>(get.relid));
	Relation rel = rel_guard.get();
	if (rel == nullptr)
		return false;

	/* For partitioned tables, preserve the (possibly pruned) sum of surviving
	 * leaf cardinalities already seeded on LogicalGet::base_cardinality. */
	const size_t base_cardinality = get.is_partitioned
		? get.base_cardinality
		: EstimateBaseRelationCardinalityImpl(rel, get.base_cardinality);
	out_stats.cardinality = base_cardinality;

	TupleDesc tupdesc = RelationGetDescr(rel);
	for (int attno = 1; attno <= tupdesc->natts; ++attno)
	{
		Form_pg_attribute attr = TupleDescAttr(tupdesc, attno - 1);
		if (attr->attisdropped)
			continue;

		ScopedSysCacheTuple tuple = ScopedSysCacheTuple::Search3(
			STATRELATTINH,
			ObjectIdGetDatum(static_cast<Oid>(get.relid)),
			Int16GetDatum(attno),
			BoolGetDatum(get.is_partitioned));
		yaap::ColumnBinding binding{get.table_index, yaap::ProjectionIndex{static_cast<size_t>(attno - 1)}};
		Oid atttype = InvalidOid;
		int32 atttypmod = -1;
		Oid attcollation = InvalidOid;
		InvokePgKernelCall([&]() {
			get_atttypetypmodcoll(get.relid, attno, &atttype, &atttypmod, &attcollation);
		});
		int16 typLen = 0;
		bool typByVal = false;
		char typAlign = 0;
		Oid base_atttype = InvalidOid;
		InvokePgKernelCall([&]() {
			get_typlenbyvalalign(atttype, &typLen, &typByVal, &typAlign);
			base_atttype = getBaseType(atttype);
		});
		if (!OidIsValid(base_atttype))
			base_atttype = atttype;

		auto pg = std::make_shared<PgColumnCatalogStats>();
		pg->type_oid = atttype;
		pg->base_type_oid = base_atttype;
		pg->collation_oid = attcollation;
		pg->type_len = typLen;
		pg->type_by_val = typByVal;

		yaap::ColumnStats column;
		column.binding = binding;
		column.base_cardinality = base_cardinality;
		column.base_table_index = get.table_index.index;
		column.SetHasStats();
		column.table_name = get.table_name;
		column.column_name = NameStr(attr->attname);

		if (tuple.valid())
		{
			auto *pg_stats = reinterpret_cast<Form_pg_statistic>(GETSTRUCT(tuple.get()));
			column.SetHasCatalogStats();
			column.distinct.distinct_count = DistinctFromPG(pg_stats->stadistinct, base_cardinality);
			column.base_distinct_count = column.distinct.distinct_count;
			column.null_fraction = pg_stats->stanullfrac;

			ExtractedStatsSlot mcv_slot;
			if (LoadStatsSlot(tuple.get(), STATISTIC_KIND_MCV, InvalidOid,
							  ATTSTATSSLOT_VALUES | ATTSTATSSLOT_NUMBERS, mcv_slot))
			{
				pg->equality_op = mcv_slot.staop;
				pg->mcv_total_frequency = SumFrequencies(mcv_slot.numbers);
				pg->mcv_values = std::move(mcv_slot.values);
				pg->mcv_frequencies = std::move(mcv_slot.numbers);
				for (auto &buf : mcv_slot.owned_buffers)
					pg->owned_datum_buffers.push_back(std::move(buf));
			}

			ExtractedStatsSlot histogram_slot;
			if (LoadStatsSlot(tuple.get(), STATISTIC_KIND_HISTOGRAM, InvalidOid,
							  ATTSTATSSLOT_VALUES, histogram_slot))
			{
				pg->sort_op = histogram_slot.staop;
				pg->histogram_bounds = std::move(histogram_slot.values);
				for (auto &buf : histogram_slot.owned_buffers)
					pg->owned_datum_buffers.push_back(std::move(buf));
			}

			bool have_bounds = false;
			double min_bound = 0.0;
			double max_bound = 0.0;
			auto record_bound = [&](Datum d) {
				double v = 0.0;
				if (!DatumToScalarDouble(d, base_atttype, v))
					return;
				if (!have_bounds)
				{
					min_bound = v;
					max_bound = v;
					have_bounds = true;
				}
				else
				{
					min_bound = std::min(min_bound, v);
					max_bound = std::max(max_bound, v);
				}
			};
			if (!pg->histogram_bounds.empty())
			{
				record_bound(pg->histogram_bounds.front());
				record_bound(pg->histogram_bounds.back());
			}
			for (Datum mcv : pg->mcv_values)
				record_bound(mcv);
			if (have_bounds)
				column.SetScalarBounds(min_bound, max_bound);
			tuple.Reset();
		}
		else
		{
			column.distinct.distinct_count = std::max<size_t>(1, base_cardinality == 0 ? 1 : base_cardinality);
			column.base_distinct_count = column.distinct.distinct_count;
		}
		column.filtered_distinct_count = column.base_distinct_count;

		column.host_column_stats = pg;
		out_stats.column_stats[static_cast<size_t>(attno - 1)] = std::move(column);
	}

	/* Extract non-partial, non-expression unique/primary keys for multi-column
	 * join cardinality estimation. */
	ScopedPgList idx_oids(InvokePgKernelCall([&]() { return RelationGetIndexList(rel); }));
	ListCell *lc = nullptr;
	foreach(lc, idx_oids.get())
	{
		const Oid idx_oid = lfirst_oid(lc);
		ScopedSysCacheTuple idx_tup = ScopedSysCacheTuple::Search1(
			INDEXRELID, ObjectIdGetDatum(idx_oid));
		if (!idx_tup.valid())
			continue;
		auto *idx_form = reinterpret_cast<Form_pg_index>(GETSTRUCT(idx_tup.get()));
		if (!idx_form->indisunique || !idx_form->indisvalid ||
			!idx_form->indisready || !idx_form->indislive ||
			idx_form->indnkeyatts <= 0)
			continue;
		const bool no_pred_or_expr = InvokePgKernelCall([&]() {
			return heap_attisnull(idx_tup.get(), Anum_pg_index_indpred, nullptr) &&
				   heap_attisnull(idx_tup.get(), Anum_pg_index_indexprs, nullptr);
		});
		if (!no_pred_or_expr)
			continue;

		yaap::CatalogUniqueKey uk;
		uk.domain_cardinality = std::max<size_t>(1, base_cardinality);
		uk.columns.reserve(static_cast<size_t>(idx_form->indnkeyatts));
		bool valid_cols = true;
		for (int a = 0; a < idx_form->indnkeyatts; ++a)
		{
			const AttrNumber raw_attno = idx_form->indkey.values[a];
			if (raw_attno <= 0 || raw_attno > tupdesc->natts)
			{
				valid_cols = false;
				break;
			}
			Form_pg_attribute kattr = TupleDescAttr(tupdesc, raw_attno - 1);
			if (kattr->attisdropped)
			{
				valid_cols = false;
				break;
			}
			uk.columns.push_back(yaap::ProjectionIndex{static_cast<size_t>(raw_attno - 1)});
		}
		if (!valid_cols || uk.columns.empty())
			continue;
		std::sort(uk.columns.begin(), uk.columns.end(), [](const auto &a, const auto &b) {
			return a.index < b.index;
		});
		uk.columns.erase(std::unique(uk.columns.begin(), uk.columns.end()), uk.columns.end());
		bool dup = false;
		for (auto &existing : out_stats.unique_keys)
		{
			if (existing.columns == uk.columns)
			{
				existing.domain_cardinality = std::max(existing.domain_cardinality, uk.domain_cardinality);
				dup = true;
				break;
			}
		}
		if (!dup)
			out_stats.unique_keys.push_back(std::move(uk));
	}

	return true;
}

double
PgStatsProvider::EstimateComparisonSelectivity(
	const yaap::ColumnStats &column,
	const yaap::BoundConstantExpression *constant,
	const std::string &op_name) const
{
	const auto pg = std::static_pointer_cast<const PgColumnCatalogStats>(column.host_column_stats);
	if (!pg)
		return -1.0;
	if (op_name == "=")
		return EstimateEqualitySel(column, *pg, constant);
	if (op_name == "<" || op_name == "<=" || op_name == ">" || op_name == ">=")
		return EstimateRangeSel(column, *pg, constant, op_name);
	return -1.0;
}

double
PgStatsProvider::EstimateCombinedSelectivity(
	const yaap::ColumnStats &column,
	const std::vector<yaap::ColumnFilterConstraint> &constraints) const
{
	if (constraints.empty())
		return -1.0;
	const auto pg = std::static_pointer_cast<const PgColumnCatalogStats>(column.host_column_stats);
	if (!pg)
		return -1.0;

	Datum equality_value = 0;
	const yaap::BoundConstantExpression *equality_constant = nullptr;
	for (const auto &constraint : constraints)
	{
		if (constraint.op_name != "=")
			continue;
		Datum value = 0;
		if (!ConvertConstantToDatum(constraint.constant, pg->type_oid, value))
			return -1.0;
		if (equality_constant != nullptr &&
			!DatumEqualsForColumn(*pg, value, equality_value))
			return 0.0;
		equality_constant = constraint.constant;
		equality_value = value;
	}

	if (equality_constant != nullptr)
	{
		for (const auto &constraint : constraints)
		{
			if (!DatumSatisfiesComparison(equality_value, equality_value, constraint.op_name, *pg) &&
				constraint.op_name == "=")
				return 0.0;
			if (constraint.op_name != "=")
			{
				Datum value = 0;
				if (!ConvertConstantToDatum(constraint.constant, pg->type_oid, value))
					return -1.0;
				if (!DatumSatisfiesComparison(equality_value, value, constraint.op_name, *pg))
					return 0.0;
			}
		}
		return EstimateEqualitySel(column, *pg, equality_constant);
	}

	if (pg->histogram_bounds.empty() || !OidIsValid(pg->sort_op))
		return -1.0;

	std::vector<Datum> constraint_values;
	constraint_values.reserve(constraints.size());
	for (const auto &constraint : constraints)
	{
		Datum value = 0;
		if (!ConvertConstantToDatum(constraint.constant, pg->type_oid, value))
			return -1.0;
		constraint_values.push_back(value);
	}

	double histogram_fraction = 0.0;
	bool all_standard_bounds = true;
	bool has_low = false;
	bool low_inclusive = false;
	Datum low_datum = 0;
	const yaap::BoundConstantExpression *low_constant = nullptr;
	bool has_high = false;
	bool high_inclusive = false;
	Datum high_datum = 0;

	for (size_t i = 0; i < constraints.size(); ++i)
	{
		const auto &op = constraints[i].op_name;
		const Datum d = constraint_values[i];
		if (op == ">" || op == ">=")
		{
			const bool inc = (op == ">=");
			if (!has_low ||
				CompareDatums(low_datum, d, pg->sort_op, pg->collation_oid) ||
				(DatumEqualsForColumn(*pg, low_datum, d) && low_inclusive && !inc))
			{
				has_low = true;
				low_inclusive = inc;
				low_datum = d;
				low_constant = constraints[i].constant;
			}
		}
		else if (op == "<" || op == "<=")
		{
			const bool inc = (op == "<=");
			if (!has_high ||
				CompareDatums(d, high_datum, pg->sort_op, pg->collation_oid) ||
				(DatumEqualsForColumn(*pg, d, high_datum) && high_inclusive && !inc))
			{
				has_high = true;
				high_inclusive = inc;
				high_datum = d;
			}
		}
		else
		{
			all_standard_bounds = false;
		}
	}

	if (has_low && has_high)
	{
		const bool inverted = CompareDatums(high_datum, low_datum, pg->sort_op, pg->collation_oid);
		const bool equal = DatumEqualsForColumn(*pg, low_datum, high_datum);
		if (inverted)
			return 0.0;
		if (equal)
		{
			if (low_inclusive && high_inclusive && all_standard_bounds && low_constant != nullptr)
				return EstimateEqualitySel(column, *pg, low_constant);
			return 0.0;
		}
	}

	bool used_cdf = false;
	if (all_standard_bounds && (has_low || has_high))
	{
		double cdf_low = 0.0;
		double cdf_high = 1.0;
		bool ok = true;
		if (has_low)
			ok = ok && EstimateHistogramCdf(*pg, low_datum, cdf_low);
		if (has_high)
			ok = ok && EstimateHistogramCdf(*pg, high_datum, cdf_high);
		if (ok)
		{
			histogram_fraction = std::clamp(cdf_high - cdf_low, 0.0, 1.0);
			used_cdf = true;
		}
	}

	if (!used_cdf)
	{
		for (Datum bound : pg->histogram_bounds)
		{
			bool satisfies_all = true;
			for (size_t i = 0; i < constraints.size(); ++i)
			{
				if (!DatumSatisfiesComparison(bound, constraint_values[i], constraints[i].op_name, *pg))
				{
					satisfies_all = false;
					break;
				}
			}
			if (satisfies_all)
				histogram_fraction += 1.0;
		}
		histogram_fraction /= static_cast<double>(pg->histogram_bounds.size());
	}

	const double non_null = std::max(0.0, 1.0 - column.null_fraction);
	const double non_mcv = std::max(0.0, non_null - pg->mcv_total_frequency);
	double mcv_fraction = 0.0;
	for (size_t i = 0; i < pg->mcv_values.size() && i < pg->mcv_frequencies.size(); ++i)
	{
		bool satisfies_all = true;
		for (size_t j = 0; j < constraints.size(); ++j)
		{
			if (!DatumSatisfiesComparison(pg->mcv_values[i], constraint_values[j], constraints[j].op_name, *pg))
			{
				satisfies_all = false;
				break;
			}
		}
		if (satisfies_all)
			mcv_fraction += pg->mcv_frequencies[i];
	}

	const double selectivity = mcv_fraction + histogram_fraction * non_mcv;
	return used_cdf ? std::clamp(selectivity, 1e-4, 1.0) : std::clamp(selectivity, 0.0, 1.0);
}

const PgStatsProvider &
PgStatsProvider::Instance() noexcept
{
	static const PgStatsProvider instance;
	return instance;
}

size_t
PgStatsProvider::EstimateBaseRelationCardinality(uint32_t relid, size_t fallback)
{
	if (!OidIsValid(static_cast<Oid>(relid)))
		return fallback;
	ScopedRelation rel_guard = ScopedRelation::Open(static_cast<Oid>(relid), NoLock);
	return EstimateBaseRelationCardinalityImpl(rel_guard.get(), fallback);
}

size_t
PgStatsProvider::EstimatePartitionLeafCardinality(uint32_t relid)
{
	if (!OidIsValid(static_cast<Oid>(relid)))
		return 0;
	ScopedRelation rel_guard = ScopedRelation::Open(static_cast<Oid>(relid), NoLock);
	BlockNumber pages = 0;
	double reltuples = 0.0;
	QueryPgRelSize(rel_guard.get(), pages, reltuples);
	if (reltuples > 0.0)
		return static_cast<size_t>(reltuples);
	return static_cast<size_t>(pages) * 100u;
}

bool
PgStatsProvider::RelAttrBigintExceedsCap(
	uint32_t raw_relid,
	int16_t raw_attnum,
	bool inh,
	int64_t cap,
	bool &out_found_stats)
{
	out_found_stats = false;
	const Oid relid = static_cast<Oid>(raw_relid);
	const AttrNumber attnum = static_cast<AttrNumber>(raw_attnum);
	if (!OidIsValid(relid) || attnum <= 0)
		return true;
	return InvokePgKernelCall([&]() -> bool {
		if (get_atttype(relid, attnum) != INT8OID)
			return false;
		HeapTuple stat_tup = SearchSysCache3(
			STATRELATTINH,
			ObjectIdGetDatum(relid),
			Int16GetDatum(attnum),
			BoolGetDatum(inh));
		if (!HeapTupleIsValid(stat_tup))
			return false;
		out_found_stats = true;
		bool exceeds = false;
		const int kinds[2] = {STATISTIC_KIND_MCV, STATISTIC_KIND_HISTOGRAM};
		for (int kind : kinds)
		{
			AttStatsSlot sslot{};
			if (!get_attstatsslot(&sslot, stat_tup, kind, InvalidOid, ATTSTATSSLOT_VALUES))
				continue;
			for (int i = 0; i < sslot.nvalues; ++i)
			{
				const int64_t v = DatumGetInt64(sslot.values[i]);
				if (v <= -cap || v >= cap)
				{
					exceeds = true;
					break;
				}
			}
			free_attstatsslot(&sslot);
			if (exceeds)
				break;
		}
		ReleaseSysCache(stat_tup);
		return exceeds;
	});
}

bool
PgStatsProvider::UnanalyzedRelAttrBigintExceedsCap(
	uint32_t raw_relid,
	int16_t raw_attnum,
	int64_t cap)
{
	const Oid relid = static_cast<Oid>(raw_relid);
	const AttrNumber attnum = static_cast<AttrNumber>(raw_attnum);
	if (!OidIsValid(relid) || attnum <= 0)
		return true;
	constexpr BlockNumber kMaxExactSampleBlocks = 4;
	constexpr uint32_t kMaxExactSampleTuples = 2048;
	return InvokePgKernelCall([&]() -> bool {
		if (get_atttype(relid, attnum) != INT8OID)
			return false;
		Relation rel = table_open(relid, NoLock);
		if (rel == nullptr || rel->rd_rel == nullptr)
		{
			if (rel != nullptr)
				table_close(rel, NoLock);
			return true;
		}
		const char relkind = rel->rd_rel->relkind;
		if ((relkind != RELKIND_RELATION && relkind != RELKIND_MATVIEW) ||
			rel->rd_rel->relam != HEAP_TABLE_AM_OID)
		{
			table_close(rel, NoLock);
			return true;
		}
		const BlockNumber nblocks = RelationGetNumberOfBlocks(rel);
		if (nblocks == 0)
		{
			table_close(rel, NoLock);
			return false;
		}
		if (nblocks > kMaxExactSampleBlocks)
		{
			table_close(rel, NoLock);
			return true;
		}

		TupleDesc tupdesc = RelationGetDescr(rel);
		TableScanDesc sdesc = pg_yaap_compat_table_beginscan(rel, SnapshotAny, 0, nullptr);
		bool exceeds = false;
		uint32_t seen = 0;
		HeapTuple htup = nullptr;
		while ((htup = heap_getnext(sdesc, ForwardScanDirection)) != nullptr)
		{
			if (++seen > kMaxExactSampleTuples)
			{
				exceeds = true;
				break;
			}
			bool isnull = false;
			const Datum d = heap_getattr(htup, attnum, tupdesc, &isnull);
			if (!isnull)
			{
				const int64_t v = DatumGetInt64(d);
				if (v <= -cap || v >= cap)
				{
					exceeds = true;
					break;
				}
			}
		}
		table_endscan(sdesc);
		table_close(rel, NoLock);
		return exceeds;
	});
}

bool
PgStatsProvider::InspectBareNumericAttrStats(
	uint32_t raw_relid,
	int16_t raw_attnum,
	bool inh,
	bool &out_found_tuple,
	int &io_max_int_digits,
	int &io_max_scale,
	bool &io_needs_wide128)
{
	out_found_tuple = false;
	const Oid relid = static_cast<Oid>(raw_relid);
	const AttrNumber attnum = static_cast<AttrNumber>(raw_attnum);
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
			~PackedGuard() noexcept
			{
				if (det != nullptr && det != raw)
					InvokePgCleanupNoThrow([d = det]() { pfree(d); });
			}
		} guard{raw_vl, packed};

		if (PgNumericIsSpecial(packed))
			return true;

		const int dscale = PgNumericDscale(packed);
		if (dscale < 0)
			return false;
		const int ndigits = PgNumericNDigits(packed);
		const int weight = PgNumericWeight(packed);
		const char *digits_bytes = PgNumericDigitsBytes(packed);

		/* Measure significant fractional precision from base-10000 digits rather
		 * than raw dscale: PostgreSQL numeric_div pads trailing zeros (e.g.
		 * dscale=20 for -0.63000000000000000000), which should neither force a
		 * false fallback nor widen bounded bare NUMERIC columns unnecessarily. */
		int actual_scale = 0;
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
			~SlotGuard() noexcept { InvokePgCleanupNoThrow([p = s]() { free_attstatsslot(p); }); }
		} slot_guard{&sslot};

		for (int i = 0; i < sslot.nvalues; ++i)
		{
			if (!inspect_datum(sslot.values[i]))
				return false;
		}
	}
	return (io_max_int_digits + std::max(yaap::core::kDefaultNumericScale, io_max_scale)) <= 38;
}

}  // namespace yaap::postgres
