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
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/like_match.hpp"
#include "parallel/pipeline/filter_eval.hpp"
#include "parallel/pipeline/physical_filter.hpp"
#include "util/bitmask_util.hpp"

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

	/* Freshly allocated slot must satisfy Strong Invariant: all_valid == true, all 32 words == ~0ULL. */
	auto &vm_fresh = chunk.validity(5);
	assert(vm_fresh.all_valid);
	for (uint16_t w = 0; w < pg_yaap::ValidityMask<pg_yaap::DEFAULT_CHUNK_SIZE>::kWordCount; ++w)
		assert(vm_fresh.words[w] == ~uint64_t{0});

	chunk.set_null(0, 5);
	chunk.set_null(0, 64);
	chunk.set_null(1, 64);
	chunk.set_null(1, 129);
	auto &vm0 = chunk.validity(0);
	auto &vm1 = chunk.validity(1);
	assert(!vm0.all_valid && !vm1.all_valid);
	assert(vm0.row_is_null(5) && vm0.row_is_null(64) && vm0.row_is_valid(6));
	assert(vm1.row_is_valid(5) && vm1.row_is_null(64) && vm1.row_is_null(129));

	auto &out_vm = chunk.validity(2);
	out_vm.combine_and(vm0, vm1, 130);
	for (uint16_t r = 0; r < 130; ++r)
	{
		const bool expect_null = (r == 5 || r == 64 || r == 129);
		assert(chunk.is_null(2, r) == expect_null);
	}

	/* Self-aliasing combine_and (lhs == this and rhs == this). */
	pg_yaap::ValidityMask<pg_yaap::DEFAULT_CHUNK_SIZE> alias_lhs;
	alias_lhs.copy_from(vm0, 130);
	alias_lhs.combine_and(alias_lhs, vm1, 130);
	pg_yaap::ValidityMask<pg_yaap::DEFAULT_CHUNK_SIZE> alias_rhs;
	alias_rhs.copy_from(vm1, 130);
	alias_rhs.combine_and(vm0, alias_rhs, 130);
	for (uint16_t r = 0; r < 130; ++r)
	{
		const bool expect_null = (r == 5 || r == 64 || r == 129);
		assert(alias_lhs.row_is_null(r) == expect_null);
		assert(alias_rhs.row_is_null(r) == expect_null);
	}

	/* set_range_null / set_range_valid spanning word boundaries (0, 1, 63, 64, 65, 127, 128, 2047, 2048). */
	pg_yaap::ValidityMask<pg_yaap::DEFAULT_CHUNK_SIZE> rmask;
	rmask.set_range_null(63, 66); /* bits 63..128 across words 0, 1, 2 */
	assert(!rmask.all_valid);
	assert(rmask.row_is_valid(62) && rmask.row_is_null(63) && rmask.row_is_null(64) &&
		   rmask.row_is_null(65) && rmask.row_is_null(127) && rmask.row_is_null(128) &&
		   rmask.row_is_valid(129));
	rmask.set_range_valid(64, 64); /* restores bits 64..127 in word 1 */
	assert(rmask.row_is_null(63) && rmask.row_is_valid(64) && rmask.row_is_valid(127) &&
		   rmask.row_is_null(128));
	rmask.set_range_valid(63, 1);
	rmask.set_range_valid(128, 1);
	rmask.recompute_all_valid(2048);
	assert(rmask.all_valid);
	for (uint16_t w = 0; w < rmask.kWordCount; ++w)
		assert(rmask.words[w] == ~uint64_t{0});

	rmask.set_range_null(2047, 1);
	assert(!rmask.all_valid && rmask.row_is_null(2047) && rmask.row_is_valid(2046));
	rmask.set_range_valid(0, 2048);
	rmask.recompute_all_valid(2048);
	assert(rmask.all_valid);

	/* Exercise full 2048-row from_null_bytes / to_null_bytes round-trip across all 32 64-bit words
	 * and non-unit byte flags (0x02, 0x80, 0xFF). */
	uint8_t raw_flags[pg_yaap::DEFAULT_CHUNK_SIZE];
	uint8_t unpacked_flags[pg_yaap::DEFAULT_CHUNK_SIZE];
	for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
		raw_flags[r] = (r % 17 == 0) ? static_cast<uint8_t>(1 + (r % 250)) : 0;
	Chunk full_chunk;
	full_chunk.count = pg_yaap::DEFAULT_CHUNK_SIZE;
	auto &fvm = full_chunk.validity(3);
	fvm.from_null_bytes(raw_flags, pg_yaap::DEFAULT_CHUNK_SIZE);
	assert(!fvm.all_valid);
	full_chunk.validity(4).copy_from(fvm, pg_yaap::DEFAULT_CHUNK_SIZE);
	full_chunk.validity(4).to_null_bytes(unpacked_flags, pg_yaap::DEFAULT_CHUNK_SIZE);
	for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
	{
		const bool exp_null = (r % 17 == 0);
		assert(fvm.row_is_null(r) == exp_null);
		assert(full_chunk.is_null(4, r) == exp_null);
		assert(unpacked_flags[r] == (exp_null ? 1 : 0));
	}

	/* reset_lightweight() restores all_valid == true and all 32 words == ~0ULL. */
	full_chunk.reset_lightweight();
	assert(full_chunk.validity(3).all_valid);
	assert(full_chunk.validity(4).all_valid);
	for (uint16_t w = 0; w < fvm.kWordCount; ++w)
	{
		assert(full_chunk.validity(3).words[w] == ~uint64_t{0});
		assert(full_chunk.validity(4).words[w] == ~uint64_t{0});
	}

	/* copy_from from unallocated (all-valid) source overwrites previously nulled slot in dst. */
	Chunk dst_chunk;
	dst_chunk.count = 16;
	dst_chunk.int64_columns[0][3] = 42;
	dst_chunk.set_null(0, 3);
	assert(dst_chunk.is_null(0, 3) && !dst_chunk.validity(0).all_valid);
	Chunk valid_src;
	valid_src.count = 16;
	for (uint16_t r = 0; r < 16; ++r)
		valid_src.int64_columns[0][r] = static_cast<int64_t>(r + 100);
	dst_chunk.copy_from(valid_src);
	assert(dst_chunk.validity(0).all_valid);
	for (uint16_t r = 0; r < 16; ++r)
		assert(!dst_chunk.is_null(0, r) && dst_chunk.int64_columns[0][r] == static_cast<int64_t>(r + 100));

	/* compact_selection(): (a) non-identity permutation; (b) identity prefix dropping tail NULLs. */
	Chunk cmp_chunk;
	cmp_chunk.count = 130;
	for (uint16_t r = 0; r < 130; ++r)
		cmp_chunk.int32_columns[0][r] = static_cast<int32_t>(r);
	cmp_chunk.set_null(0, 64);
	cmp_chunk.set_null(0, 129);
	cmp_chunk.sel.row_ids[0] = 63;
	cmp_chunk.sel.row_ids[1] = 64;
	cmp_chunk.sel.row_ids[2] = 129;
	cmp_chunk.sel.count = 3;
	cmp_chunk.has_selection = true;
	cmp_chunk.compact_selection();
	assert(cmp_chunk.count == 3 && !cmp_chunk.validity(0).all_valid);
	assert(!cmp_chunk.is_null(0, 0) && cmp_chunk.is_null(0, 1) && cmp_chunk.is_null(0, 2));

	Chunk id_chunk;
	id_chunk.count = 130;
	for (uint16_t r = 0; r < 130; ++r)
		id_chunk.int32_columns[0][r] = static_cast<int32_t>(r);
	id_chunk.set_null(0, 100);
	id_chunk.sel.init_identity(65);
	id_chunk.has_selection = true;
	id_chunk.compact_selection();
	assert(id_chunk.count == 65 && id_chunk.validity(0).all_valid);
	assert(!id_chunk.column_has_nulls(0, id_chunk.count));
}

static void
TestConstantAndSelectionVectors()
{
	Chunk chunk;
	chunk.count = 100;
	for (uint16_t r = 0; r < 100; ++r)
	{
		chunk.int32_columns[0][r] = static_cast<int32_t>(r * 10);
		if (r == 3)
			chunk.set_null(0, r);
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
		assert(copy.int64_columns[1][r] == 99999999999LL && !copy.is_null(1, r));
		assert(copy.is_null(3, r));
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
		chunk.set_row_null(0, r, n0[r] != 0);
		if (n1[r] == 0)
			chunk.string_columns[1][r] = chunk.store_string_bytes(strs[r], static_cast<uint32_t>(std::strlen(strs[r])));
		chunk.set_row_null(1, r, n1[r] != 0);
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
	f1_in.push_back(FilterInputDesc{1, 0, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0});
	f1_in.push_back(FilterInputDesc{2, 1, yaap::core::PhysicalType::STRING, yaap::core::PhysicalType::STRING, 0, 0});
	f1_in.push_back(FilterInputDesc{3, 2, yaap::core::PhysicalType::INT64, yaap::core::PhysicalType::INT64, 0, 0});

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
	f2_in.push_back(FilterInputDesc{1, 0, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0});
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
	jchunk.set_null(0, 0);
	jchunk.int32_columns[1][0] = 7;
	jchunk.set_valid(1, 0);
	HashJoinFilterInputDesc jin[2]{
		{HashJoinOutputSide::LEFT, 0, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0},
		{HashJoinOutputSide::RIGHT, 1, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0},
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
		dchunk.set_row_null(0, r, r % 31 == 0);
		dchunk.set_row_null(1, r, r % 47 == 0);
		dchunk.set_row_null(2, r, r % 29 == 0);
		dchunk.set_row_null(3, r, r % 53 == 0);
	}
	pg_yaap::PgVector<FilterInputDesc> din;
	din.push_back(FilterInputDesc{1, 0, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0});
	din.push_back(FilterInputDesc{2, 1, yaap::core::PhysicalType::INT32, yaap::core::PhysicalType::INT32, 0, 0});
	din.push_back(FilterInputDesc{3, 2, yaap::core::PhysicalType::INT64, yaap::core::PhysicalType::INT64, 0, 0});
	din.push_back(FilterInputDesc{4, 3, yaap::core::PhysicalType::INT64, yaap::core::PhysicalType::INT64, 0, 0});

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
TestBitmaskAndGenericCompareBitExact()
{
	using namespace yaap::core::bitmask_util;
	using namespace yaap::core::kernels;
	using namespace pg_yaap::pipeline;

	/* 1. Randomized bit-exact checks for PackBoolBytes64 / PackNonZeroBytes64 / UnpackMask8ToBytes */
	const uint16_t test_lens[] = {0, 1, 7, 8, 15, 16, 63, 64, 65, 127, 128, 2047, 2048};
	uint32_t rng = 0x12345678u;
	auto next_rng = [&]() -> uint32_t {
		rng = rng * 1664525u + 1013904223u;
		return rng;
	};
	alignas(64) uint8_t bytes[pg_yaap::DEFAULT_CHUNK_SIZE];
	alignas(64) uint8_t b01[pg_yaap::DEFAULT_CHUNK_SIZE];
	for (uint16_t n : test_lens)
	{
		for (int density : {0, 1, 50, 100})
		{
			for (uint16_t i = 0; i < n; ++i)
			{
				const uint32_t r = next_rng() & 0xFFu;
				const bool nz = (density == 0) ? false : ((density == 100) ? true : ((r % 100u) < static_cast<uint32_t>(density)));
				bytes[i] = nz ? static_cast<uint8_t>(1u + (r % 255u)) : 0u;
				b01[i] = nz ? 1u : 0u;
			}
			for (uint16_t base = 0; base < n; base += 64)
			{
				const uint16_t lim = std::min<uint16_t>(64u, static_cast<uint16_t>(n - base));
				uint64_t expected = 0;
				for (uint16_t bit = 0; bit < lim; ++bit)
					if (bytes[base + bit] != 0)
						expected |= (uint64_t{1} << bit);
				assert(PackNonZeroBytes64(bytes + base, lim) == expected);
				assert(pg_yaap::detail::PackNonZeroBytes64(bytes + base, lim) == expected);
				if (lim == 64u)
					assert(PackBoolBytes64(b01 + base) == expected);
				uint16_t bit = 0;
				for (; bit + 8u <= lim; bit += 8u)
				{
					uint8_t unpacked[8];
					UnpackMask8ToBytes(static_cast<uint8_t>(expected >> bit), unpacked);
					for (uint8_t j = 0; j < 8; ++j)
						assert(unpacked[j] == b01[base + bit + j]);
				}
			}
		}
	}

	/* 2. Direct CompareConstToMask64 / CompareVarToMask64 across lengths 0..64 & 6 QualOps */
	alignas(64) int32_t i32l[64], i32r[64];
	alignas(64) int64_t i64l[64], i64r[64];
	for (int i = 0; i < 64; ++i)
	{
		i32l[i] = (i == 0) ? INT32_MIN : ((i == 1) ? INT32_MAX : static_cast<int32_t>(next_rng()) - 100000);
		i32r[i] = (i == 0) ? INT32_MAX : ((i == 2) ? INT32_MIN : static_cast<int32_t>(next_rng()) - 100000);
		i64l[i] = (i == 3) ? INT64_MIN : ((i == 4) ? INT64_MAX : static_cast<int64_t>(i32l[i]) * 1000000LL);
		i64r[i] = (i == 5) ? INT64_MIN : ((i == 6) ? INT64_MAX : static_cast<int64_t>(i32r[i]) * 1000000LL);
	}
	auto check_all_ops = [&](uint16_t lim) {
		auto check = [&](auto op_tag) {
			using Op = decltype(op_tag);
			uint64_t exp_c32 = 0, exp_v32 = 0, exp_c64 = 0, exp_v64 = 0;
			const int32_t c32 = i32r[17];
			const int64_t c64 = i64r[17];
			for (uint16_t i = 0; i < lim; ++i)
			{
				if (Op::Apply(i32l[i], c32)) exp_c32 |= (uint64_t{1} << i);
				if (Op::Apply(i32l[i], i32r[i])) exp_v32 |= (uint64_t{1} << i);
				if (Op::Apply(i64l[i], c64)) exp_c64 |= (uint64_t{1} << i);
				if (Op::Apply(i64l[i], i64r[i])) exp_v64 |= (uint64_t{1} << i);
			}
			assert(CompareConstToMask64<Op>(i32l, c32, lim) == exp_c32);
			assert(CompareVarToMask64<Op>(i32l, i32r, lim) == exp_v32);
			assert(CompareConstToMask64<Op>(i64l, c64, lim) == exp_c64);
			assert(CompareVarToMask64<Op>(i64l, i64r, lim) == exp_v64);
		};
		check(EqOp{}); check(NeOp{}); check(LtOp{}); check(LeOp{}); check(GtOp{}); check(GeOp{});
	};
	for (uint16_t lim : {0, 1, 7, 15, 16, 63, 64})
		check_all_ops(lim);

	/* 3. STRING_SQL_LIKE filter step verification (including latent 'abc' literal fix, _, \, >16 tokens) */
	Chunk schunk;
	const char *rows[8] = {"abc_def_abc", "abc", "a_c_x", "a\\%b", "hello%world", "x", "", "0%1%2%3%4%5%6%7%8%9%a%b%c%d%e%f%g%h%i"};
	(void) rows;
	const char *inputs_s[8] = {"abc_def_abc", "abc", "axc", "a%b", "helloXYZworld", "x", "", "0A1B2C3D4E5F6G7H8I9JaKbLcMdNeOfPgQhRi"};
	schunk.count = 8;
	for (uint16_t r = 0; r < 8; ++r)
	{
		schunk.string_columns[0][r] = schunk.store_string_bytes(inputs_s[r], static_cast<uint32_t>(std::strlen(inputs_s[r])));
		schunk.set_row_null(0, r, r == 5); /* row 5 ('x') is NULL */
	}
	pg_yaap::PgVector<FilterInputDesc> sin;
	sin.push_back(FilterInputDesc{1, 0, yaap::core::PhysicalType::STRING, yaap::core::PhysicalType::STRING, 0, 0});
	FilterEvalWorkspace ws{};
	uint16_t out_sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	auto run_sql_like = [&](const char *pat, std::vector<uint16_t> expected_rows) {
		const uint32_t plen = static_cast<uint32_t>(std::strlen(pat));
		pg_yaap::PgVector<char> consts;
		uint32_t offset = UINT32_MAX;
		uint64_t val = 0;
		if (plen == 0)
			offset = UINT32_MAX;
		else if (plen <= 8)
			std::memcpy(&val, pat, plen);
		else
		{
			offset = 0;
			consts.assign(pat, pat + plen);
		}
		FilterExprDesc ex[1]{{0, 1, 0, 0}};
		FilterStep st[1]{{FilterStepOp::STRING_SQL_LIKE, QualOp::EQ, 0, 0, 0, 0, offset, plen, val}};
		uint16_t n = EvalFilterProgramVectorized(sin.data(), 1, FilterInputSlotMode::SCRATCH_INPUT_INDEX, ex, 1, st, 1,
												 consts.empty() ? nullptr : consts.data(), schunk, ws, out_sel);
		assert(n == expected_rows.size());
		for (uint16_t i = 0; i < n; ++i)
			assert(out_sel[i] == expected_rows[i]);
	};
	run_sql_like("abc", {1});                   /* row 0 ('abc_def_abc') MUST NOT match 'abc'! */
	run_sql_like("a_c", {1, 2});                /* '_' single char */
	run_sql_like("a\\%b", {3});                 /* escaped '%' */
	run_sql_like("hello%world", {4});           /* multi-token */
	run_sql_like("", {6});                      /* empty string */
	run_sql_like("0%1%2%3%4%5%6%7%8%9%a%b%c%d%e%f%g%h%i", {7}); /* >16 tokens fallback */
}

static void
TestNineBankUnifiedDictionaryAndConstants()
{
	using pg_yaap::pipeline::EvalFilterProgramVectorized;
	using pg_yaap::pipeline::FilterExprDesc;
	using pg_yaap::pipeline::FilterEvalWorkspace;
	using pg_yaap::pipeline::FilterInputDesc;
	using pg_yaap::pipeline::FilterInputSlotMode;
	using pg_yaap::pipeline::FilterStep;
	using pg_yaap::pipeline::FilterStepOp;
	using pg_yaap::pipeline::QualOp;
	using yaap::core::NumericWideInt;
	using yaap::core::PhysicalType;
	using yaap::core::WideIntFromInt64;

	static_assert(sizeof(Chunk) < 64u * 1024u,
		"9-bank DataChunk<2048> must stay below 64KB inline footprint");

	Chunk chunk;
	chunk.count = 4;

	/* 1. Verify all 9 flat banks allocate & read back exact widths */
	chunk.uint8_columns[0][0] = 200;
	chunk.int16_columns[1][0] = -32000;
	chunk.int32_columns[2][0] = -123456;
	chunk.uint32_columns[3][0] = 3000000000u; /* > INT32_MAX */
	chunk.int64_columns[4][0] = -9000000000000LL;
	chunk.int128_columns[5][0] = WideIntFromInt64(1000000000000LL) * 1000000;
	chunk.float32_columns[6][0] = 1.5f;
	chunk.double_columns[7][0] = 2.25;
	chunk.string_columns[8][0] = chunk.store_string_bytes("hello", 5);

	assert(chunk.get_uint8(0, 0) == 200);
	assert(chunk.get_int16(1, 0) == -32000);
	assert(chunk.get_int32(2, 0) == -123456);
	assert(chunk.get_uint32(3, 0) == 3000000000u);
	assert(chunk.get_int64(4, 0) == -9000000000000LL);
	assert(chunk.get_int128(5, 0) == WideIntFromInt64(1000000000000LL) * 1000000);
	assert(chunk.get_float32(6, 0) == 1.5f);
	assert(chunk.get_double(7, 0) == 2.25);
	assert(std::memcmp(chunk.get_string_ptr(8, 0), "hello", 5) == 0);

	/* 2. Constant slots across narrow/unsigned/wide/float32 banks */
	chunk.set_uint8_constant(9, 42);
	chunk.set_int16_constant(10, -77);
	chunk.set_uint32_constant(11, 3500000000u);
	chunk.set_int128_constant(12, WideIntFromInt64(9876543210123LL) * 1000);
	chunk.set_float32_constant(13, -3.25f);
	assert(chunk.get_uint8(9, 3) == 42);
	assert(chunk.get_int16(10, 3) == -77);
	assert(chunk.get_uint32(11, 3) == 3500000000u);
	assert(chunk.get_int128(12, 3) == WideIntFromInt64(9876543210123LL) * 1000);
	assert(chunk.get_float32(13, 3) == -3.25f);
	chunk.materialize_constant_slot(12, chunk.count);
	assert(!chunk.is_constant(12) && chunk.int128_columns.has_slot(12));
	assert(chunk.int128_columns[12][2] == WideIntFromInt64(9876543210123LL) * 1000);

	/* 3. Unified per-slot dictionary across INT16 & INT128 */
	chunk.int16_columns[14][0] = 10;
	chunk.int16_columns[14][1] = 20;
	chunk.int128_columns[15][0] = WideIntFromInt64(1111111111111LL) * 100;
	chunk.int128_columns[15][1] = WideIntFromInt64(2222222222222LL) * 100;
	const uint16_t dict_idx[4] = {1, 0, 1, 0};
	chunk.set_dictionary(16, PhysicalType::INT16, 14, dict_idx, 4);
	chunk.set_dictionary(17, PhysicalType::INT128, 15, dict_idx, 4);
	assert(chunk.has_dictionary(16) && chunk.get_int16(16, 0) == 20 && chunk.get_int16(16, 1) == 10);
	assert(chunk.has_dictionary(17) && chunk.get_int128(17, 0) == chunk.int128_columns[15][1]);
	chunk.materialize_dictionary_slot(17, chunk.count);
	assert(!chunk.has_dictionary(17) && chunk.int128_columns[17][0] == chunk.int128_columns[15][1]);

	/* 4. Native FilterStepOp: UINT8, INT16, UINT32 (>2^31 unsigned order), FLOAT32 */
	Chunk fchunk;
	fchunk.count = 3;
	fchunk.uint8_columns[0][0] = 65; fchunk.uint8_columns[0][1] = 250; fchunk.uint8_columns[0][2] = 66;
	fchunk.int16_columns[1][0] = -10; fchunk.int16_columns[1][1] = 5; fchunk.int16_columns[1][2] = 20;
	fchunk.uint32_columns[2][0] = 10u; fchunk.uint32_columns[2][1] = 3000000000u; fchunk.uint32_columns[2][2] = 2000000000u;
	fchunk.float32_columns[3][0] = 1.0f; fchunk.float32_columns[3][1] = 5.5f; fchunk.float32_columns[3][2] = 2.5f;

	pg_yaap::PgVector<FilterInputDesc> inputs;
	inputs.push_back(FilterInputDesc{1, 0, PhysicalType::INT8, PhysicalType::INT8, 0, 0});
	inputs.push_back(FilterInputDesc{2, 1, PhysicalType::INT16, PhysicalType::INT16, 0, 0});
	inputs.push_back(FilterInputDesc{3, 2, PhysicalType::UINT32, PhysicalType::UINT32, 0, 0});
	inputs.push_back(FilterInputDesc{4, 3, PhysicalType::FLOAT32, PhysicalType::FLOAT32, 0, 0});

	float f_thresh = 2.0f;
	uint32_t f_bits = 0;
	std::memcpy(&f_bits, &f_thresh, sizeof(float));
	FilterStep steps[4]{
		{FilterStepOp::UINT8_CMP_CONST, QualOp::GT, 0, 0, 0, 0, UINT32_MAX, 0, 100},
		{FilterStepOp::INT16_CMP_CONST, QualOp::GE, 1, 0, 1, 0, UINT32_MAX, 0, 0},
		{FilterStepOp::UINT32_CMP_CONST, QualOp::GT, 2, 0, 2, 0, UINT32_MAX, 0, 2500000000u},
		{FilterStepOp::FLOAT32_CMP_CONST, QualOp::GT, 3, 0, 3, 0, UINT32_MAX, 0, f_bits},
	};
	FilterExprDesc exprs[4]{
		{0, 1, 0, 0}, {1, 1, 1, 0}, {2, 1, 2, 0}, {3, 1, 3, 0}
	};
	FilterEvalWorkspace ws{};
	uint16_t sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	const uint16_t matched = EvalFilterProgramVectorized(
		inputs.data(), 4, FilterInputSlotMode::SCRATCH_INPUT_INDEX,
		exprs, 4, steps, 4, nullptr, fchunk, ws, sel);
	assert(matched == 1 && sel[0] == 1);
}

int
main()
{
	TestFootprintAndSimdAlignment();
	TestValidityMaskOps();
	TestConstantAndSelectionVectors();
	TestVectorizedKleeneFilterAndLazyChaining();
	TestBitmaskAndGenericCompareBitExact();
	TestNineBankUnifiedDictionaryAndConstants();
	return 0;
}
