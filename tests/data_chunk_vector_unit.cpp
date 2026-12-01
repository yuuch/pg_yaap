extern "C" {
#include "postgres.h"
#include "utils/memutils.h"
}

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/data_chunk.hpp"
#include "parallel/pipeline/filter_eval.hpp"
#include "parallel/pipeline/physical_filter.hpp"

MemoryContext CurrentMemoryContext = nullptr;

extern "C" {

void *
MemoryContextAlloc(MemoryContext, Size size)
{
	return std::malloc(size ? size : 1);
}

void *
MemoryContextAllocZero(MemoryContext, Size size)
{
	return std::calloc(1, size ? size : 1);
}

void *
MemoryContextAllocAligned(MemoryContext, Size size, Size alignto, int flags)
{
	const size_t align = alignto < sizeof(void *) ? sizeof(void *) : alignto;
	const size_t rounded = ((size ? size : 1) + align - 1) & ~(align - 1);
	void *ptr = nullptr;
	if (posix_memalign(&ptr, align, rounded) != 0)
		std::abort();
	if (flags & MCXT_ALLOC_ZERO)
		std::memset(ptr, 0, rounded);
	return ptr;
}

void
pfree(void *ptr)
{
	std::free(ptr);
}

#undef fprintf
#undef vfprintf
#undef vsnprintf

void
ExceptionalCondition(const char *cond, const char *file, int line)
{
	::fprintf(stderr, "ASSERT FAILED: %s at %s:%d\n", cond, file, line);
	std::abort();
}

bool
errstart_cold(int elevel, const char *)
{
	return elevel >= ERROR;
}

int
errmsg_internal(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	::vfprintf(stderr, fmt, ap);
	::fprintf(stderr, "\n");
	va_end(ap);
	return 0;
}

void
errfinish(const char *, int, const char *)
{
	std::abort();
}

Datum
numeric_in(PG_FUNCTION_ARGS)
{
	(void) fcinfo;
	return 0;
}

Numeric
int64_div_fast_to_numeric(int64, int)
{
	return nullptr;
}

} /* extern "C" */

using Chunk = pg_yaap::DataChunk<pg_yaap::DEFAULT_CHUNK_SIZE>;

static void
TestFootprintAndSimdAlignment()
{
	/* Verify elimination of the 1.45 MB static inline bloat. */
	static_assert(sizeof(Chunk) < 64u * 1024u,
		"DataChunk<2048> should remain lightweight until slots are allocated");
	static_assert(alignof(Chunk) == pg_yaap::kVectorSimdAlignment,
		"DataChunk must be 64B aligned");

	Chunk chunk;
	assert(chunk.int64_columns.max_slot_count == 0);
	int64_t *col0 = chunk.int64_columns[0];
	double *fcol2 = chunk.double_columns[2];
	assert(reinterpret_cast<uintptr_t>(col0) % pg_yaap::kVectorSimdAlignment == 0);
	assert(reinterpret_cast<uintptr_t>(fcol2) % pg_yaap::kVectorSimdAlignment == 0);
	assert(chunk.int64_columns.max_slot_count == 1);
	assert(chunk.int32_columns.max_slot_count == 0);
}

static void
TestValidityMaskOps()
{
	Chunk chunk;
	chunk.count = 130;
	uint8_t *n0 = chunk.nulls[0];
	uint8_t *n1 = chunk.nulls[1];
	std::memset(n0, 0, 130);
	std::memset(n1, 0, 130);
	n0[5] = 1;
	n0[64] = 1;
	n1[64] = 1;
	n1[129] = 1;

	auto &vm0 = chunk.sync_validity_from_nulls(0, 130);
	auto &vm1 = chunk.sync_validity_from_nulls(1, 130);
	assert(!vm0.all_valid && !vm1.all_valid);
	assert(vm0.row_is_null(5) && vm0.row_is_null(64) && vm0.row_is_valid(6));
	assert(vm1.row_is_valid(5) && vm1.row_is_null(64) && vm1.row_is_null(129));

	auto &out_vm = chunk.validity(2);
	out_vm.combine_and(vm0, vm1, 130);
	chunk.sync_nulls_from_validity(2, 130);
	for (uint16_t r = 0; r < 130; ++r)
	{
		const bool expect_null = (r == 5 || r == 64 || r == 129);
		assert(chunk.is_null(2, r) == expect_null);
	}

	/* Exercise full 2048-row SIMD pack/unpack across all 32 64-bit words and
	 * non-unit null byte values (e.g. 0x02, 0x80, 0xFF). */
	Chunk full_chunk;
	full_chunk.count = pg_yaap::DEFAULT_CHUNK_SIZE;
	uint8_t *fn = full_chunk.nulls[3];
	for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
		fn[r] = (r % 17 == 0) ? static_cast<uint8_t>(1 + (r % 250)) : 0;
	auto &fvm = full_chunk.sync_validity_from_nulls(3, pg_yaap::DEFAULT_CHUNK_SIZE);
	assert(!fvm.all_valid);
	full_chunk.validity(4) = fvm;
	full_chunk.sync_nulls_from_validity(4, pg_yaap::DEFAULT_CHUNK_SIZE);
	for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
	{
		const bool exp_null = (r % 17 == 0);
		assert(fvm.row_is_null(r) == exp_null);
		assert(full_chunk.is_null(4, r) == exp_null);
	}
}

static void
TestConstantAndSelectionVectors()
{
	Chunk chunk;
	chunk.count = 100;
	for (uint16_t r = 0; r < 100; ++r)
	{
		chunk.int32_columns[0][r] = static_cast<int32_t>(r * 10);
		chunk.nulls[0][r] = (r == 3) ? 1 : 0;
	}

	/* O(1) Constant Vectors: zero flat array allocation for slots 1, 2, 3! */
	chunk.set_int64_constant(1, 99999999999LL, false);
	chunk.set_string_constant(2, "constant_payload_str", 20, false);
	chunk.set_int64_constant(3, 0, true /* NULL constant */);

	assert(chunk.is_constant(1) && chunk.is_constant(2) && chunk.is_constant(3));
	assert(!chunk.int64_columns.has_slot(1));
	assert(!chunk.string_columns.has_slot(2));
	assert(chunk.string_arena.size() == 20); /* Stored ONCE, not 100 times! */

	for (uint16_t r = 0; r < 100; ++r)
	{
		assert(chunk.get_int64(1, r) == 99999999999LL && !chunk.is_null(1, r));
		assert(std::memcmp(chunk.get_string_ptr(2, r), "constant_payload_str", 20) == 0);
		assert(chunk.is_null(3, r));
	}

	/* Apply lazy SelectionVector: keep rows {2, 3, 50, 99}. */
	chunk.sel.row_ids[0] = 2;
	chunk.sel.row_ids[1] = 3;
	chunk.sel.row_ids[2] = 50;
	chunk.sel.row_ids[3] = 99;
	chunk.sel.count = 4;
	chunk.has_selection = true;
	assert(chunk.logical_count() == 4);

	/* Copy preserves lazy selection + unexpanded constants. */
	Chunk copy = chunk;
	assert(copy.has_selection && copy.logical_count() == 4);
	assert(copy.is_constant(1) && !copy.int64_columns.has_slot(1));

	/* compact_selection() compacts flat slot 0 while keeping constants O(1). */
	copy.compact_selection();
	assert(!copy.has_selection && copy.count == 4);
	assert(copy.is_constant(1) && !copy.int64_columns.has_slot(1));
	assert(copy.get_int32(0, 0) == 20 && !copy.is_null(0, 0));
	assert(copy.is_null(0, 1));
	assert(copy.get_int32(0, 2) == 500);
	assert(copy.get_int32(0, 3) == 990);

	/* flatten() materializes constants for the 4 surviving rows. */
	copy.flatten();
	assert(!copy.is_encoded());
	assert(copy.int64_columns.has_slot(1));
	for (uint16_t r = 0; r < 4; ++r)
	{
		assert(copy.int64_columns[1][r] == 99999999999LL && copy.nulls[1][r] == 0);
		assert(copy.nulls[3][r] == 1);
		assert(std::memcmp(copy.get_string_ptr(2, r), "constant_payload_str", 20) == 0);
	}
}

static void
TestVectorizedKleeneFilterAndLazyChaining()
{
	using namespace pg_yaap::pipeline;

	Chunk chunk;
	chunk.count = 8;
	/* Slot 0: int32 [10, NULL, 20, 30, NULL, 40, 10, 50]
	 * Slot 1: string ["abc_ok", NULL, "abc_no", "xyz_ok", "abc_xx", "zzz", "xyz_2", NULL]
	 * Slot 2: Constant Vector = 100 */
	const int32_t vals[8] = {10, 0, 20, 30, 0, 40, 10, 50};
	const uint8_t n0[8]   = {0, 1, 0, 0, 1, 0, 0, 0};
	const char *strs[8]   = {"abc_ok", "", "abc_no", "xyz_ok", "abc_xx", "zzz", "xyz_2", ""};
	const uint8_t n1[8]   = {0, 1, 0, 0, 0, 0, 0, 1};
	for (uint16_t r = 0; r < 8; ++r)
	{
		chunk.int32_columns[0][r] = vals[r];
		chunk.nulls[0][r] = n0[r];
		if (n1[r] == 0)
			chunk.string_columns[1][r] = chunk.store_string_bytes(strs[r], static_cast<uint32_t>(std::strlen(strs[r])));
		chunk.nulls[1][r] = n1[r];
	}
	chunk.set_int64_constant(2, 100, false);

	/* Filter 1: NOT (slot0 = 10) AND NOT (slot1 LIKE 'abc%') AND (const_slot2 = 100)
	 * Kleene 3-valued check:
	 *  - Row 0: 10=10 -> NOT(T)=F
	 *  - Row 1: slot0 NULL -> NOT(UNKNOWN)=UNKNOWN -> MUST BE REJECTED!
	 *  - Row 2: 20!=10 (T), 'abc_no' LIKE 'abc%' (T) -> NOT(T)=F
	 *  - Row 3: 30!=10 (T), 'xyz_ok' LIKE 'abc%' (F) -> NOT(F)=T -> SURVIVES
	 *  - Row 4: slot0 NULL -> REJECTED
	 *  - Row 5: 40!=10 (T), 'zzz' LIKE 'abc%' (F) -> NOT(F)=T -> SURVIVES
	 *  - Row 6: 10=10 -> F
	 *  - Row 7: 50!=10 (T), slot1 NULL -> NOT(UNKNOWN)=UNKNOWN -> MUST BE REJECTED!
	 * Surviving physical rows MUST be strictly {3, 5}. */
	pg_yaap::PgVector<FilterInputDesc> f1_in;
	f1_in.push_back(FilterInputDesc{1, 0, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0, 0});
	f1_in.push_back(FilterInputDesc{2, 1, ColumnDecodeKind::STRING_REF, ColumnDecodeKind::STRING_REF, 0, 0});
	f1_in.push_back(FilterInputDesc{3, 2, ColumnDecodeKind::INT64_INT8, ColumnDecodeKind::INT64_INT8, 0, 0});

	pg_yaap::PgVector<char> f1_consts;
	f1_consts.insert(f1_consts.end(), {'a', 'b', 'c'});

	pg_yaap::PgVector<FilterStep> f1_steps;
	/* Expr 0: NOT (in0 == 10) -> reg0 = (in0 == 10), reg1 = NOT reg0 */
	f1_steps.push_back(FilterStep{FilterStepOp::INT32_CMP_CONST, QualOp::EQ, 0, 0, 0, 0, UINT32_MAX, 0, 10});
	f1_steps.push_back(FilterStep{FilterStepOp::BOOL_NOT, QualOp::EQ, 0, 0, 1, 0, UINT32_MAX, 0, 0});
	/* Expr 1: NOT (in1 PREFIX 'abc') -> reg2 = prefix, reg3 = NOT reg2 */
	f1_steps.push_back(FilterStep{FilterStepOp::STRING_PREFIX_LIKE, QualOp::EQ, 1, 0, 2, 0, 0, 3, 0});
	f1_steps.push_back(FilterStep{FilterStepOp::BOOL_NOT, QualOp::EQ, 2, 0, 3, 0, UINT32_MAX, 0, 0});
	/* Expr 2: in2 (Constant Vector) == 100 -> reg4 */
	f1_steps.push_back(FilterStep{FilterStepOp::INT64_CMP_CONST, QualOp::EQ, 2, 0, 4, 0, UINT32_MAX, 0, 100});

	pg_yaap::PgVector<FilterExprDesc> f1_exprs;
	f1_exprs.push_back(FilterExprDesc{0, 2, 1, 0});
	f1_exprs.push_back(FilterExprDesc{2, 2, 3, 0});
	f1_exprs.push_back(FilterExprDesc{4, 1, 4, 0});

	PhysicalFilter filter1(InvalidDsaPointer, f1_in, f1_exprs, f1_steps, f1_consts);
	ExecCtx ctx{};
	auto state1 = filter1.GetOperatorState(ctx);
	assert(filter1.AcceptsEncodedVectors());
	const auto res1 = filter1.ExecuteInPlace(ctx, chunk, *state1);
	assert(res1 == OperatorResultType::HAVE_MORE_OUTPUT);
	/* Verify lazy SelectionVector: chunk.count is STILL 8 (no column compaction!),
	 * while logical_count() == 2 with physical rows {3, 5}. */
	assert(chunk.count == 8);
	assert(chunk.has_selection && chunk.logical_count() == 2);
	assert(chunk.sel.row_ids[0] == 3 && chunk.sel.row_ids[1] == 5);
	assert(chunk.is_constant(2) && !chunk.int64_columns.has_slot(2));

	/* Filter 2 chained on lazy SelectionVector: slot0 > 35 -> keeps only physical row 5! */
	pg_yaap::PgVector<FilterInputDesc> f2_in;
	f2_in.push_back(FilterInputDesc{1, 0, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0, 0});
	pg_yaap::PgVector<FilterStep> f2_steps;
	f2_steps.push_back(FilterStep{FilterStepOp::INT32_CMP_CONST, QualOp::GT, 0, 0, 0, 0, UINT32_MAX, 0, 35});
	pg_yaap::PgVector<FilterExprDesc> f2_exprs;
	f2_exprs.push_back(FilterExprDesc{0, 1, 0, 0});
	PhysicalFilter filter2(InvalidDsaPointer, f2_in, f2_exprs, f2_steps, pg_yaap::PgVector<char>());
	auto state2 = filter2.GetOperatorState(ctx);
	const auto res2 = filter2.ExecuteInPlace(ctx, chunk, *state2);
	assert(res2 == OperatorResultType::HAVE_MORE_OUTPUT);
	assert(chunk.has_selection && chunk.logical_count() == 1);
	assert(chunk.sel.row_ids[0] == 5);
	assert(chunk.get_int32(0, chunk.physical_row(0)) == 40);

	/* Also verify Join row-0 Kleene 3-valued logic: NULL OR TRUE == TRUE, NOT(NULL) == FALSE */
	Chunk jchunk;
	jchunk.count = 1;
	jchunk.nulls[0][0] = 1;
	jchunk.int32_columns[1][0] = 7;
	jchunk.nulls[1][0] = 0;
	HashJoinFilterInputDesc jin[2]{
		{HashJoinOutputSide::LEFT, 0, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0},
		{HashJoinOutputSide::RIGHT, 1, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0},
	};
	FilterStep jsteps_not_null[2]{
		{FilterStepOp::INT32_CMP_CONST, QualOp::EQ, 0, 0, 0, 0, UINT32_MAX, 0, 7},
		{FilterStepOp::BOOL_NOT, QualOp::EQ, 0, 0, 1, 0, UINT32_MAX, 0, 0},
	};
	FilterExprDesc jexpr_not_null[1]{{0, 2, 1, 0}};
	assert(!EvalJoinFilterProgramAtRow0(jin, 2, jexpr_not_null, 1, jsteps_not_null, 2, nullptr, jchunk));

	FilterStep jsteps_null_or_true[3]{
		{FilterStepOp::INT32_CMP_CONST, QualOp::EQ, 0, 0, 0, 0, UINT32_MAX, 0, 7},
		{FilterStepOp::INT32_CMP_CONST, QualOp::EQ, 1, 0, 1, 0, UINT32_MAX, 0, 7},
		{FilterStepOp::BOOL_OR, QualOp::EQ, 0, 1, 2, 0, UINT32_MAX, 0, 0},
	};
	FilterExprDesc jexpr_null_or_true[1]{{0, 3, 2, 0}};
	assert(EvalJoinFilterProgramAtRow0(jin, 2, jexpr_null_or_true, 1, jsteps_null_or_true, 3, nullptr, jchunk));

	/* Exhaustively verify 2048-row SIMD compare-const & compare-var kernels
	 * across all 6 QualOps, signed extremes, and null masks. */
	Chunk dchunk;
	dchunk.count = pg_yaap::DEFAULT_CHUNK_SIZE;
	for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
	{
		const int32_t v32 = (r == 0) ? INT32_MIN : ((r == 1) ? INT32_MAX : static_cast<int32_t>(r) - 1000);
		const int32_t w32 = static_cast<int32_t>(500 - static_cast<int32_t>(r));
		dchunk.int32_columns[0][r] = v32;
		dchunk.int32_columns[1][r] = w32;
		dchunk.int64_columns[2][r] = (r == 2) ? INT64_MIN : ((r == 3) ? INT64_MAX : static_cast<int64_t>(v32) * 100000LL);
		dchunk.int64_columns[3][r] = static_cast<int64_t>(w32) * 100000LL;
		dchunk.nulls[0][r] = (r % 31 == 0) ? 1 : 0;
		dchunk.nulls[1][r] = (r % 47 == 0) ? 1 : 0;
		dchunk.nulls[2][r] = (r % 29 == 0) ? 1 : 0;
		dchunk.nulls[3][r] = (r % 53 == 0) ? 1 : 0;
	}
	pg_yaap::PgVector<FilterInputDesc> din;
	din.push_back(FilterInputDesc{1, 0, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0, 0});
	din.push_back(FilterInputDesc{2, 1, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0, 0});
	din.push_back(FilterInputDesc{3, 2, ColumnDecodeKind::INT64_INT8, ColumnDecodeKind::INT64_INT8, 0, 0});
	din.push_back(FilterInputDesc{4, 3, ColumnDecodeKind::INT64_INT8, ColumnDecodeKind::INT64_INT8, 0, 0});

	const QualOp ops[6] = {QualOp::LE, QualOp::LT, QualOp::EQ, QualOp::GE, QualOp::GT, QualOp::NE};
	auto eval_op = [](int64_t a, int64_t b, QualOp op) -> bool {
		switch (op) {
			case QualOp::LE: return a <= b;
			case QualOp::LT: return a <  b;
			case QualOp::EQ: return a == b;
			case QualOp::GE: return a >= b;
			case QualOp::GT: return a >  b;
			case QualOp::NE: return a != b;
		}
		return false;
	};
	FilterEvalWorkspace ws{};
	uint16_t out_sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	for (QualOp op : ops)
	{
		FilterExprDesc ex[1]{{0, 1, 0, 0}};
		FilterStep st_c32[1]{{FilterStepOp::INT32_CMP_CONST, op, 0, 0, 0, 0, UINT32_MAX, 0, static_cast<uint64_t>(static_cast<int64_t>(-25))}};
		uint16_t n_c32 = EvalFilterProgramVectorized(din.data(), 4, FilterInputSlotMode::SCRATCH_INPUT_INDEX, ex, 1, st_c32, 1, nullptr, dchunk, ws, out_sel);
		uint16_t exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(0, r) && eval_op(dchunk.get_int32(0, r), -25, op))
				assert(out_sel[exp++] == r);
		assert(n_c32 == exp);

		FilterStep st_v32[1]{{FilterStepOp::INT32_CMP_VAR, op, 0, 1, 0, 0, UINT32_MAX, 0, 0}};
		uint16_t n_v32 = EvalFilterProgramVectorized(din.data(), 4, FilterInputSlotMode::SCRATCH_INPUT_INDEX, ex, 1, st_v32, 1, nullptr, dchunk, ws, out_sel);
		exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(0, r) && !dchunk.is_null(1, r) && eval_op(dchunk.get_int32(0, r), dchunk.get_int32(1, r), op))
				assert(out_sel[exp++] == r);
		assert(n_v32 == exp);

		FilterStep st_c64[1]{{FilterStepOp::INT64_CMP_CONST, op, 2, 0, 0, 0, UINT32_MAX, 0, static_cast<uint64_t>(-2500000LL)}};
		uint16_t n_c64 = EvalFilterProgramVectorized(din.data(), 4, FilterInputSlotMode::SCRATCH_INPUT_INDEX, ex, 1, st_c64, 1, nullptr, dchunk, ws, out_sel);
		exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(2, r) && eval_op(dchunk.get_int64(2, r), -2500000LL, op))
				assert(out_sel[exp++] == r);
		assert(n_c64 == exp);

		FilterStep st_v64[1]{{FilterStepOp::INT64_CMP_VAR, op, 2, 3, 0, 0, UINT32_MAX, 0, 0}};
		uint16_t n_v64 = EvalFilterProgramVectorized(din.data(), 4, FilterInputSlotMode::SCRATCH_INPUT_INDEX, ex, 1, st_v64, 1, nullptr, dchunk, ws, out_sel);
		exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(2, r) && !dchunk.is_null(3, r) && eval_op(dchunk.get_int64(2, r), dchunk.get_int64(3, r), op))
				assert(out_sel[exp++] == r);
		assert(n_v64 == exp);
	}
}

static void
TestSelfContainedDictionaryOps()
{
	/* Self-contained dictionary: dict_size (6, including synthetic NULL at 5) > count (4). */
	Chunk chunk;
	chunk.count = 4;
	const char *dict_strs[5] = {"TRUCK", "RAIL", "MAIL", "SHIP", "LONG_CARRIER_NAME_X"};
	for (uint16_t d = 0; d < 5; ++d)
	{
		chunk.string_columns[0][d] = chunk.store_string_bytes(
			dict_strs[d], static_cast<uint32_t>(std::strlen(dict_strs[d])));
		chunk.nulls[0][d] = (d == 2) ? 1 : 0; /* dict entry 2 is NULL too */
	}
	/* Synthetic NULL entry at dict_size - 1 = 5. */
	chunk.string_columns[0][5] = pg_yaap::VecStringRef{0, 0, 0};
	chunk.nulls[0][5] = 1;
	const uint16_t s_codes[4] = {4, 5, 0, 2};
	chunk.set_string_dictionary(0, 0, s_codes, 4, 6);
	assert(chunk.has_dict_bit(0) && !chunk.has_dict_bit(1));
	assert(!chunk.any_cross_slot_dict);

	/* Self-contained int32 dictionary on slot 1 (no nulls). */
	chunk.int32_columns[1][0] = 65; /* 'A' */
	chunk.int32_columns[1][1] = 82; /* 'R' */
	chunk.int32_columns[1][2] = 78; /* 'N' */
	for (uint16_t d = 0; d < 3; ++d)
		chunk.nulls[1][d] = 0;
	const uint16_t i_codes[4] = {1, 0, 2, 1};
	chunk.set_int32_dictionary(1, 1, i_codes, 4, 3);
	assert(chunk.has_dict_bit(0) && chunk.has_dict_bit(1) && !chunk.has_dict_bit(2));
	assert(chunk.has_any_dictionary() && chunk.has_any_dictionary_on_slot(0) && chunk.has_any_dictionary_on_slot(1));
	assert(!chunk.any_cross_slot_dict);

	/* Ensure stale bits past dict_size on nulls[1] don't fool column_has_nulls(). */
	chunk.nulls[1][3] = 1;
	assert(!chunk.column_has_nulls(1, chunk.count));
	assert(chunk.column_has_nulls(0, chunk.count));

	/* Verify is_null() does not infinitely recurse when source_slot == slot. */
	assert(!chunk.is_null(0, 0));
	assert(chunk.is_null(0, 1));
	assert(!chunk.is_null(0, 2));
	assert(chunk.is_null(0, 3));
	assert(std::memcmp(chunk.get_string_ptr(0, 0), "LONG_CARRIER_NAME_X", 19) == 0);
	assert(std::memcmp(chunk.get_string_ptr(0, 2), "TRUCK", 5) == 0);

	auto sview = chunk.vector_view(0, pg_yaap::VecPhysicalType::STRING_REF);
	assert(sview.encoding == pg_yaap::VecEncodingKind::DICTIONARY);
	assert(sview.source_slot == 0 && sview.dict_size == 6);
	auto iview = chunk.vector_view(1, pg_yaap::VecPhysicalType::INT32);
	assert(iview.encoding == pg_yaap::VecEncodingKind::DICTIONARY);
	assert(iview.source_slot == 1 && iview.dict_size == 3);

	/* Selection vector + copy_from preserves full [0..dict_size) when dict_size > count. */
	chunk.sel.row_ids[0] = 2; /* s_codes[2]=0 (TRUCK), i_codes[2]=2 (78) */
	chunk.sel.row_ids[1] = 0; /* s_codes[0]=4 (LONG_CARRIER_NAME_X), i_codes[0]=1 (82) */
	chunk.sel.count = 2;
	chunk.has_selection = true;

	Chunk copy = chunk;
	assert(copy.has_dict_bit(0) && copy.has_dict_bit(1) && !copy.has_dict_bit(2));
	assert(copy.has_string_dictionary(0) && copy.string_dict_size(0) == 6);
	assert(copy.has_int32_dictionary(1) && copy.int32_dict_size(1) == 3);
	copy.compact_selection();
	assert(!copy.has_selection && copy.count == 2);
	assert(copy.has_string_dictionary(0) && copy.has_int32_dictionary(1));
	assert(!copy.is_null(0, 0) && std::memcmp(copy.get_string_ptr(0, 0), "TRUCK", 5) == 0);
	assert(!copy.is_null(0, 1) && std::memcmp(copy.get_string_ptr(0, 1), "LONG_CARRIER_NAME_X", 19) == 0);
	assert(copy.get_int32(1, 0) == 78 && copy.get_int32(1, 1) == 82);

	/* Selective single-slot materialization keeps sibling dictionary alive & clears bit. */
	copy.materialize_dictionary_slot(1, copy.count);
	assert(!copy.has_dict_bit(1) && copy.has_dict_bit(0));
	assert(!copy.has_int32_dictionary(1) && copy.has_any_dictionary_on_slot(0));
	assert(copy.has_string_dictionary(0));
	assert(copy.int32_columns[1][0] == 78 && copy.int32_columns[1][1] == 82);

	/* Flatten expands remaining string dictionary and clears all dict bits. */
	copy.flatten();
	assert(!copy.has_any_dictionary() && !copy.has_dict_bit(0) && !copy.any_cross_slot_dict);
	assert(std::memcmp(copy.get_string_ptr(0, 0), "TRUCK", 5) == 0);
	assert(std::memcmp(copy.get_string_ptr(0, 1), "LONG_CARRIER_NAME_X", 19) == 0);

	/* Cross-slot dictionary (slot 65 > 64 word boundary referencing source_slot 2):
	 * verify word-1 bitmask, any_cross_slot_dict, and materialize_dictionaries_referencing(). */
	Chunk cross;
	cross.count = 3;
	cross.int64_columns[2][0] = 1001;
	cross.int64_columns[2][1] = 2002;
	cross.int64_columns[2][2] = 0;
	cross.nulls[2][0] = 0;
	cross.nulls[2][1] = 0;
	cross.nulls[2][2] = 1;
	const uint16_t cross_idx[3] = {1, 2, 0};
	cross.set_int64_dictionary(65, 2, cross_idx, 3, 3);
	assert(cross.any_cross_slot_dict && cross.has_any_dictionary());
	assert(cross.has_dict_bit(65) && cross.has_int64_dictionary(65) && !cross.has_dict_bit(2));
	assert(cross.get_int64(65, 0) == 2002 && cross.is_null(65, 1) && cross.get_int64(65, 2) == 1001);

	cross.materialize_dictionaries_referencing(2, cross.count);
	assert(!cross.has_int64_dictionary(65) && !cross.has_dict_bit(65));
	assert(!cross.has_any_dictionary() && !cross.any_cross_slot_dict);
	assert(!cross.is_null(65, 0) && cross.get_int64(65, 0) == 2002);
	assert(cross.is_null(65, 1));
	assert(!cross.is_null(65, 2) && cross.get_int64(65, 2) == 1001);

	/* clear_dictionary_slot and clear_dictionaries keep bitmask consistent. */
	cross.set_double_dictionary(130, 130, cross_idx, 3, 3);
	cross.set_int32_dictionary(5, 5, cross_idx, 3, 3);
	assert(cross.has_dict_bit(130) && cross.has_dict_bit(5) && cross.has_any_dictionary());
	cross.clear_dictionary_slot(130);
	assert(!cross.has_dict_bit(130) && cross.has_dict_bit(5) && cross.has_any_dictionary());
	cross.clear_dictionaries();
	assert(!cross.has_dict_bit(5) && !cross.has_any_dictionary() && !cross.any_cross_slot_dict);
}

static void
TestDictionaryFilterDomain()
{
	using namespace pg_yaap::pipeline;

	/* 6 logical rows over a 5-entry self-contained string dictionary (entry 4 = NULL)
	 * and a 4-entry self-contained int32 dictionary (entry 3 = NULL). */
	Chunk chunk;
	chunk.count = 6;
	const char *dict_s[4] = {"AIR", "AIR REG", "TRUCK_LONG_VALUE", "RAIL"};
	for (uint16_t d = 0; d < 4; ++d)
	{
		chunk.string_columns[0][d] = chunk.store_string_bytes(
			dict_s[d], static_cast<uint32_t>(std::strlen(dict_s[d])));
		chunk.nulls[0][d] = 0;
	}
	chunk.string_columns[0][4] = pg_yaap::VecStringRef{0, 0, 0};
	chunk.nulls[0][4] = 1;
	const uint16_t s_codes[6] = {0, 1, 2, 4, 3, 2};
	chunk.set_string_dictionary(0, 0, s_codes, 6, 5);

	chunk.int32_columns[1][0] = 10;
	chunk.int32_columns[1][1] = 20;
	chunk.int32_columns[1][2] = 30;
	chunk.int32_columns[1][3] = 0;
	chunk.nulls[1][0] = 0;
	chunk.nulls[1][1] = 0;
	chunk.nulls[1][2] = 0;
	chunk.nulls[1][3] = 1;
	const uint16_t i_codes[6] = {0, 1, 2, 1, 3, 0};
	chunk.set_int32_dictionary(1, 1, i_codes, 6, 4);

	pg_yaap::PgVector<FilterInputDesc> fin;
	fin.push_back(FilterInputDesc{1, 0, ColumnDecodeKind::STRING_REF, ColumnDecodeKind::STRING_REF, 0, 0});
	fin.push_back(FilterInputDesc{2, 1, ColumnDecodeKind::INT32_INT4, ColumnDecodeKind::INT32_INT4, 0, 0});

	auto pack_c8 = [](const char *s, size_t n) -> uint64_t {
		uint64_t v = 0;
		std::memcpy(&v, s, n);
		return v;
	};

	/* Predicates exercised in dictionary domain:
	 * 0: NOT (s0 = 'AIR')              -> row 0 False, row 3 NULL->UNKNOWN, rows {1,2,4,5} True
	 * 1: s0 LIKE '%_LONG_%'            -> rows {2,5} True, row 3 UNKNOWN, others False
	 * 2: i1 >= 10 AND i1 IS NOT NULL   -> row 4 False, row 0/1/2/3/5 True
	 * 3: s0 LIKE 'TRUCK%VALUE'         -> rows {2,5} True
	 * Combined surviving rows MUST be {2, 5}, and dictionaries MUST remain active! */
	pg_yaap::PgVector<char> consts;
	const uint32_t off_contains = 0;
	const char *pat_c = "_LONG_"; /* len 6 */
	consts.insert(consts.end(), pat_c, pat_c + 6);
	const uint32_t off_like = static_cast<uint32_t>(consts.size());
	const char *pat_l = "TRUCK%VALUE"; /* len 11 */
	consts.insert(consts.end(), pat_l, pat_l + 11);

	pg_yaap::PgVector<FilterStep> steps;
	/* Expr 0 */
	steps.push_back(FilterStep{FilterStepOp::STRING_EQ_CONST, QualOp::EQ, 0, 0, 0, 0, UINT32_MAX, 3, pack_c8("AIR", 3)});
	steps.push_back(FilterStep{FilterStepOp::BOOL_NOT, QualOp::EQ, 0, 0, 1, 0, UINT32_MAX, 0, 0});
	/* Expr 1 */
	steps.push_back(FilterStep{FilterStepOp::STRING_CONTAINS_LIKE, QualOp::EQ, 0, 0, 2, 0, off_contains, 6, 0});
	/* Expr 2 */
	steps.push_back(FilterStep{FilterStepOp::INT32_CMP_CONST, QualOp::GE, 1, 0, 3, 0, UINT32_MAX, 0, 10});
	steps.push_back(FilterStep{FilterStepOp::IS_NOT_NULL, QualOp::EQ, 1, 0, 4, 0, UINT32_MAX, 0, 0});
	/* Expr 3 */
	steps.push_back(FilterStep{FilterStepOp::STRING_SQL_LIKE, QualOp::EQ, 0, 0, 5, 0, off_like, 11, 0});

	pg_yaap::PgVector<FilterExprDesc> exprs;
	exprs.push_back(FilterExprDesc{0, 2, 1, 0});
	exprs.push_back(FilterExprDesc{2, 1, 2, 0});
	exprs.push_back(FilterExprDesc{3, 1, 3, 0});
	exprs.push_back(FilterExprDesc{4, 1, 4, 0});
	exprs.push_back(FilterExprDesc{5, 1, 5, 0});

	PhysicalFilter filter(InvalidDsaPointer, fin, exprs, steps, consts);
	ExecCtx ctx{};
	auto st = filter.GetOperatorState(ctx);
	const auto res = filter.ExecuteInPlace(ctx, chunk, *st);
	assert(res == OperatorResultType::HAVE_MORE_OUTPUT);
	assert(chunk.has_selection && chunk.logical_count() == 2);
	assert(chunk.sel.row_ids[0] == 2 && chunk.sel.row_ids[1] == 5);
	assert(chunk.has_string_dictionary(0) && chunk.has_int32_dictionary(1));

	/* Chained filter on SelectionVector + dictionary: STRING_PREFIX_LIKE('TRUCK_L') & IS_NULL check */
	pg_yaap::PgVector<FilterInputDesc> fin2;
	fin2.push_back(FilterInputDesc{1, 0, ColumnDecodeKind::STRING_REF, ColumnDecodeKind::STRING_REF, 0, 0});
	pg_yaap::PgVector<char> consts2;
	const char *pat_p = "TRUCK_L"; /* len 7 */
	consts2.insert(consts2.end(), pat_p, pat_p + 7);
	pg_yaap::PgVector<FilterStep> steps2;
	steps2.push_back(FilterStep{FilterStepOp::STRING_PREFIX_LIKE, QualOp::EQ, 0, 0, 0, 0, 0, 7, 0});
	steps2.push_back(FilterStep{FilterStepOp::IS_NULL, QualOp::EQ, 0, 0, 1, 0, UINT32_MAX, 0, 0});
	steps2.push_back(FilterStep{FilterStepOp::BOOL_NOT, QualOp::EQ, 1, 0, 2, 0, UINT32_MAX, 0, 0});
	pg_yaap::PgVector<FilterExprDesc> exprs2;
	exprs2.push_back(FilterExprDesc{0, 1, 0, 0});
	exprs2.push_back(FilterExprDesc{1, 2, 2, 0});

	PhysicalFilter filter2(InvalidDsaPointer, fin2, exprs2, steps2, consts2);
	auto st2 = filter2.GetOperatorState(ctx);
	const auto res2 = filter2.ExecuteInPlace(ctx, chunk, *st2);
	assert(res2 == OperatorResultType::HAVE_MORE_OUTPUT);
	assert(chunk.has_selection && chunk.logical_count() == 2);
	assert(chunk.sel.row_ids[0] == 2 && chunk.sel.row_ids[1] == 5);
	assert(chunk.has_string_dictionary(0) && chunk.has_int32_dictionary(1));
}

int
main()
{
	TestFootprintAndSimdAlignment();
	TestValidityMaskOps();
	TestConstantAndSelectionVectors();
	TestVectorizedKleeneFilterAndLazyChaining();
	TestSelfContainedDictionaryOps();
	TestDictionaryFilterDomain();
	return 0;
}
