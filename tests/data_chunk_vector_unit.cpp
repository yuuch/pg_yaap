extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "utils/memutils.h"
#include "utils/numeric.h"
}

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "vector/pg_data_chunk.hpp"
#include "expression/expr_executor.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/binary_executor.hpp"
#include "functions/kernels/like_match.hpp"
#include "operators/filter_proj/physical_filter.hpp"
#include "runtime/pipeline_expr_eval.hpp"
#include "util/bitmask_util.hpp"

sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;
static size_t g_mock_aligned_alloc_calls = 0;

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
MemoryContextAllocExtended(MemoryContext, Size size, int flags)
{
	if (flags & MCXT_ALLOC_ZERO)
		return std::calloc(1, size ? size : 1);
	return std::malloc(size ? size : 1);
}

void *
palloc(Size size)
{
	return std::malloc(size ? size : 1);
}

char *
pstrdup(const char *in)
{
	const size_t n = std::strlen(in) + 1;
	char *out = static_cast<char *>(palloc(n));
	std::memcpy(out, in, n);
	return out;
}

ErrorData *CopyErrorData(void) { return nullptr; }
void FlushErrorState(void) {}
void FreeErrorData(ErrorData *edata) { std::free(edata); }
void ReThrowError(ErrorData *) { std::abort(); }
void pg_re_throw(void) { std::abort(); }
bool errstart(int elevel, const char *) { return elevel >= ERROR; }

void *
MemoryContextAllocAligned(MemoryContext, Size size, Size alignto, int flags)
{
	++g_mock_aligned_alloc_calls;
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

MemoryContext
AllocSetContextCreateInternal(MemoryContext, const char *, Size, Size, Size)
{
	return nullptr;
}

void
MemoryContextDelete(MemoryContext)
{
}

#undef fprintf
#undef vfprintf
#undef vsnprintf

int
pg_snprintf(char *str, size_t count, const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	const int rc = ::vsnprintf(str, count, fmt, ap);
	va_end(ap);
	return rc;
}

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
errcode(int)
{
	return 0;
}

int
errmsg(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	::vfprintf(stderr, fmt, ap);
	::fprintf(stderr, "\n");
	va_end(ap);
	return 0;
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
	using yaap::core::BoundExprDesc;
	using yaap::core::CmpKind;
	using yaap::core::ExprProgram;
	using yaap::core::FunctionRegistry;
	using yaap::core::KernelBindData;
	using yaap::core::LogicalType;
	using yaap::core::MakeStepOperand;
	using yaap::core::NativeKernelId;
	using yaap::core::SerializedExprStep;
	using yaap::core::StepKind;
	using yaap::core::StepOperand;

	const FunctionRegistry &freg = FunctionRegistry::Instance();
	constexpr uint8_t kS = static_cast<uint8_t>(ExprEvalScratchState::kScratchSlotBase);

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
	 * Surviving physical rows MUST be strictly {3, 5}. */
	ExprProgram f1_prog;
	const uint16_t fn_eq32 = f1_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
	const uint16_t fn_not = f1_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
	const uint16_t fn_pref = f1_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kStrPrefixLike, "prefix_like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean()));
	const uint16_t fn_eq64 = f1_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI64, "eq", {LogicalType::Bigint(), LogicalType::Bigint()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));

	/* Conjunct 0: NOT (slot0 = 10) */
	{
		SerializedExprStep c10{};
		c10.kind = StepKind::CONST_INT32;
		c10.out = MakeStepOperand(kS + 0, LogicalType::Integer());
		c10.imm_u64 = 10;
		f1_prog.AppendStep(c10);

		std::vector<StepOperand> eq_args{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(kS + 0, LogicalType::Integer())};
		SerializedExprStep s_eq{};
		s_eq.kind = StepKind::CALL_SCALAR;
		s_eq.func_binding_idx = fn_eq32;
		s_eq.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		s_eq.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		f1_prog.AppendStep(s_eq, &eq_args);

		std::vector<StepOperand> not_args{MakeStepOperand(kS + 1, LogicalType::Boolean())};
		SerializedExprStep s_not{};
		s_not.kind = StepKind::CALL_SCALAR;
		s_not.func_binding_idx = fn_not;
		s_not.out = MakeStepOperand(kS + 2, LogicalType::Boolean());
		f1_prog.AppendStep(s_not, &not_args);

		f1_prog.exprs.push_back(BoundExprDesc{0, 3, static_cast<uint8_t>(kS + 2), 0, 0});
	}

	/* Conjunct 1: NOT (slot1 PREFIX 'abc') */
	{
		const uint16_t first = static_cast<uint16_t>(f1_prog.steps.size());
		SerializedExprStep cpat{};
		cpat.kind = StepKind::CONST_BYTES;
		cpat.out = MakeStepOperand(kS + 3, LogicalType::Varchar());
		cpat.const_len = 3;
		cpat.const_offset = f1_prog.AppendConstBytes("abc", 3);
		f1_prog.AppendStep(cpat);

		std::vector<StepOperand> p_args{
			MakeStepOperand(1, LogicalType::Varchar()),
			MakeStepOperand(kS + 3, LogicalType::Varchar())};
		SerializedExprStep s_pref{};
		s_pref.kind = StepKind::CALL_SCALAR;
		s_pref.func_binding_idx = fn_pref;
		s_pref.out = MakeStepOperand(kS + 4, LogicalType::Boolean());
		f1_prog.AppendStep(s_pref, &p_args);

		std::vector<StepOperand> not_args{MakeStepOperand(kS + 4, LogicalType::Boolean())};
		SerializedExprStep s_not{};
		s_not.kind = StepKind::CALL_SCALAR;
		s_not.func_binding_idx = fn_not;
		s_not.out = MakeStepOperand(kS + 5, LogicalType::Boolean());
		f1_prog.AppendStep(s_not, &not_args);

		f1_prog.exprs.push_back(BoundExprDesc{first, 3, static_cast<uint8_t>(kS + 5), 0, 0});
	}

	/* Conjunct 2: slot2 (Constant Vector) = 100 */
	{
		const uint16_t first = static_cast<uint16_t>(f1_prog.steps.size());
		SerializedExprStep c100{};
		c100.kind = StepKind::CONST_INT64;
		c100.out = MakeStepOperand(kS + 6, LogicalType::Bigint());
		c100.imm_u64 = 100;
		f1_prog.AppendStep(c100);

		std::vector<StepOperand> eq_args{
			MakeStepOperand(2, LogicalType::Bigint()),
			MakeStepOperand(kS + 6, LogicalType::Bigint())};
		SerializedExprStep s_eq{};
		s_eq.kind = StepKind::CALL_SCALAR;
		s_eq.func_binding_idx = fn_eq64;
		s_eq.out = MakeStepOperand(kS + 7, LogicalType::Boolean());
		s_eq.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		f1_prog.AppendStep(s_eq, &eq_args);

		f1_prog.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + 7), 0, 0});
	}

	PhysicalFilter filter1(InvalidDsaPointer, std::move(f1_prog));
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
	ExprProgram f2_prog;
	const uint16_t fn_gt32 = f2_prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, "gt", {LogicalType::Integer(), LogicalType::Integer()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
	{
		SerializedExprStep c35{};
		c35.kind = StepKind::CONST_INT32;
		c35.out = MakeStepOperand(kS + 0, LogicalType::Integer());
		c35.imm_u64 = 35;
		f2_prog.AppendStep(c35);

		std::vector<StepOperand> gt_args{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(kS + 0, LogicalType::Integer())};
		SerializedExprStep s_gt{};
		s_gt.kind = StepKind::CALL_SCALAR;
		s_gt.func_binding_idx = fn_gt32;
		s_gt.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		s_gt.bind_data = KernelBindData::Cmp(CmpKind::GT);
		f2_prog.AppendStep(s_gt, &gt_args);
		f2_prog.exprs.push_back(BoundExprDesc{0, 2, static_cast<uint8_t>(kS + 1), 0, 0});
	}
	PhysicalFilter filter2(InvalidDsaPointer, std::move(f2_prog));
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
	uint16_t row_sel[1];
	{
		ExprProgram jp_not;
		const uint16_t jeq = jp_not.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t jnot = jp_not.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
		SerializedExprStep c7{};
		c7.kind = StepKind::CONST_INT32;
		c7.out = MakeStepOperand(kS + 0, LogicalType::Integer());
		c7.imm_u64 = 7;
		jp_not.AppendStep(c7);
		std::vector<StepOperand> a_eq{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(kS + 0, LogicalType::Integer())};
		SerializedExprStep seq{};
		seq.kind = StepKind::CALL_SCALAR;
		seq.func_binding_idx = jeq;
		seq.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		seq.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		jp_not.AppendStep(seq, &a_eq);
		std::vector<StepOperand> a_not{MakeStepOperand(kS + 1, LogicalType::Boolean())};
		SerializedExprStep snot{};
		snot.kind = StepKind::CALL_SCALAR;
		snot.func_binding_idx = jnot;
		snot.out = MakeStepOperand(kS + 2, LogicalType::Boolean());
		jp_not.AppendStep(snot, &a_not);
		jp_not.exprs.push_back(BoundExprDesc{0, 3, static_cast<uint8_t>(kS + 2), 0, 0});

		ExprEvalScratchState st_not{};
		st_not.Init(nullptr, jp_not);
		assert(EvalExprProgramSelect(ctx, jchunk, st_not, row_sel) == 0);
	}
	{
		ExprProgram jp_or;
		const uint16_t jeq = jp_or.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kCmpI32, "eq", {LogicalType::Integer(), LogicalType::Integer()},
			LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
		const uint16_t jor = jp_or.AddFuncBinding(freg.MakeNativeBoundFunction(
			NativeKernelId::kBoolOr, "or", {LogicalType::Boolean(), LogicalType::Boolean()},
			LogicalType::Boolean()));
		SerializedExprStep c7{};
		c7.kind = StepKind::CONST_INT32;
		c7.out = MakeStepOperand(kS + 0, LogicalType::Integer());
		c7.imm_u64 = 7;
		jp_or.AppendStep(c7);
		std::vector<StepOperand> a_eq0{
			MakeStepOperand(0, LogicalType::Integer()),
			MakeStepOperand(kS + 0, LogicalType::Integer())};
		SerializedExprStep seq0{};
		seq0.kind = StepKind::CALL_SCALAR;
		seq0.func_binding_idx = jeq;
		seq0.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		seq0.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		jp_or.AppendStep(seq0, &a_eq0);
		std::vector<StepOperand> a_eq1{
			MakeStepOperand(1, LogicalType::Integer()),
			MakeStepOperand(kS + 0, LogicalType::Integer())};
		SerializedExprStep seq1{};
		seq1.kind = StepKind::CALL_SCALAR;
		seq1.func_binding_idx = jeq;
		seq1.out = MakeStepOperand(kS + 2, LogicalType::Boolean());
		seq1.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		jp_or.AppendStep(seq1, &a_eq1);
		std::vector<StepOperand> a_or{
			MakeStepOperand(kS + 1, LogicalType::Boolean()),
			MakeStepOperand(kS + 2, LogicalType::Boolean())};
		SerializedExprStep sor{};
		sor.kind = StepKind::CALL_SCALAR;
		sor.func_binding_idx = jor;
		sor.out = MakeStepOperand(kS + 3, LogicalType::Boolean());
		jp_or.AppendStep(sor, &a_or);
		jp_or.exprs.push_back(BoundExprDesc{0, 4, static_cast<uint8_t>(kS + 3), 0, 0});

		ExprEvalScratchState st_or{};
		st_or.Init(nullptr, jp_or);
		assert(EvalExprProgramSelect(ctx, jchunk, st_or, row_sel) == 1 && row_sel[0] == 0);
	}

	/* Exhaustively verify 2048-row SIMD compare-const & compare-var kernels
	 * across all 6 CmpKinds, signed extremes, and null masks. */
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

	const CmpKind ops[6] = {CmpKind::LE, CmpKind::LT, CmpKind::EQ, CmpKind::GE, CmpKind::GT, CmpKind::NE};
	auto eval_op = [](int64_t a, int64_t b, CmpKind op) -> bool {
		switch (op) {
			case CmpKind::LE: return a <= b;
			case CmpKind::LT: return a <  b;
			case CmpKind::EQ: return a == b;
			case CmpKind::GE: return a >= b;
			case CmpKind::GT: return a >  b;
			case CmpKind::NE: return a != b;
			default:          return false;
		}
	};
	uint16_t out_sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	for (CmpKind op : ops)
	{
		auto run_c32 = [&]() -> uint16_t {
			ExprProgram p;
			const uint16_t fn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "cmp", {LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(), KernelBindData::Cmp(op)));
			SerializedExprStep cs{};
			cs.kind = StepKind::CONST_INT32;
			cs.out = MakeStepOperand(kS + 0, LogicalType::Integer());
			cs.imm_u64 = static_cast<uint64_t>(static_cast<int64_t>(-25));
			p.AppendStep(cs);
			std::vector<StepOperand> args{
				MakeStepOperand(0, LogicalType::Integer()),
				MakeStepOperand(kS + 0, LogicalType::Integer())};
			SerializedExprStep cmp{};
			cmp.kind = StepKind::CALL_SCALAR;
			cmp.func_binding_idx = fn;
			cmp.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
			cmp.bind_data = KernelBindData::Cmp(op);
			p.AppendStep(cmp, &args);
			p.exprs.push_back(BoundExprDesc{0, 2, static_cast<uint8_t>(kS + 1), 0, 0});
			ExprEvalScratchState st{};
			st.Init(nullptr, p);
			return EvalExprProgramSelect(ctx, dchunk, st, out_sel);
		};
		const uint16_t n_c32 = run_c32();
		uint16_t exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(0, r) && eval_op(dchunk.get_int32(0, r), -25, op))
				assert(out_sel[exp++] == r);
		assert(n_c32 == exp);

		auto run_v32 = [&]() -> uint16_t {
			ExprProgram p;
			const uint16_t fn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI32, "cmp", {LogicalType::Integer(), LogicalType::Integer()},
				LogicalType::Boolean(), KernelBindData::Cmp(op)));
			std::vector<StepOperand> args{
				MakeStepOperand(0, LogicalType::Integer()),
				MakeStepOperand(1, LogicalType::Integer())};
			SerializedExprStep cmp{};
			cmp.kind = StepKind::CALL_SCALAR;
			cmp.func_binding_idx = fn;
			cmp.out = MakeStepOperand(kS + 0, LogicalType::Boolean());
			cmp.bind_data = KernelBindData::Cmp(op);
			p.AppendStep(cmp, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, static_cast<uint8_t>(kS + 0), 0, 0});
			ExprEvalScratchState st{};
			st.Init(nullptr, p);
			return EvalExprProgramSelect(ctx, dchunk, st, out_sel);
		};
		const uint16_t n_v32 = run_v32();
		exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(0, r) && !dchunk.is_null(1, r) && eval_op(dchunk.get_int32(0, r), dchunk.get_int32(1, r), op))
				assert(out_sel[exp++] == r);
		assert(n_v32 == exp);

		auto run_c64 = [&]() -> uint16_t {
			ExprProgram p;
			const uint16_t fn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI64, "cmp", {LogicalType::Bigint(), LogicalType::Bigint()},
				LogicalType::Boolean(), KernelBindData::Cmp(op)));
			SerializedExprStep cs{};
			cs.kind = StepKind::CONST_INT64;
			cs.out = MakeStepOperand(kS + 0, LogicalType::Bigint());
			cs.imm_u64 = static_cast<uint64_t>(-2500000LL);
			p.AppendStep(cs);
			std::vector<StepOperand> args{
				MakeStepOperand(2, LogicalType::Bigint()),
				MakeStepOperand(kS + 0, LogicalType::Bigint())};
			SerializedExprStep cmp{};
			cmp.kind = StepKind::CALL_SCALAR;
			cmp.func_binding_idx = fn;
			cmp.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
			cmp.bind_data = KernelBindData::Cmp(op);
			p.AppendStep(cmp, &args);
			p.exprs.push_back(BoundExprDesc{0, 2, static_cast<uint8_t>(kS + 1), 0, 0});
			ExprEvalScratchState st{};
			st.Init(nullptr, p);
			return EvalExprProgramSelect(ctx, dchunk, st, out_sel);
		};
		const uint16_t n_c64 = run_c64();
		exp = 0;
		for (uint16_t r = 0; r < pg_yaap::DEFAULT_CHUNK_SIZE; ++r)
			if (!dchunk.is_null(2, r) && eval_op(dchunk.get_int64(2, r), -2500000LL, op))
				assert(out_sel[exp++] == r);
		assert(n_c64 == exp);

		auto run_v64 = [&]() -> uint16_t {
			ExprProgram p;
			const uint16_t fn = p.AddFuncBinding(freg.MakeNativeBoundFunction(
				NativeKernelId::kCmpI64, "cmp", {LogicalType::Bigint(), LogicalType::Bigint()},
				LogicalType::Boolean(), KernelBindData::Cmp(op)));
			std::vector<StepOperand> args{
				MakeStepOperand(2, LogicalType::Bigint()),
				MakeStepOperand(3, LogicalType::Bigint())};
			SerializedExprStep cmp{};
			cmp.kind = StepKind::CALL_SCALAR;
			cmp.func_binding_idx = fn;
			cmp.out = MakeStepOperand(kS + 0, LogicalType::Boolean());
			cmp.bind_data = KernelBindData::Cmp(op);
			p.AppendStep(cmp, &args);
			p.exprs.push_back(BoundExprDesc{0, 1, static_cast<uint8_t>(kS + 0), 0, 0});
			ExprEvalScratchState st{};
			st.Init(nullptr, p);
			return EvalExprProgramSelect(ctx, dchunk, st, out_sel);
		};
		const uint16_t n_v64 = run_v64();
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

	/* 3. kStrLike SelectFn verification (including 'abc' literal bug, _, \, >16 tokens) */
	Chunk schunk;
	const char *inputs_s[8] = {"abc_def_abc", "abc", "axc", "a%b", "helloXYZworld", "x", "", "0A1B2C3D4E5F6G7H8I9JaKbLcMdNeOfPgQhRi"};
	schunk.count = 8;
	for (uint16_t r = 0; r < 8; ++r)
	{
		schunk.string_columns[0][r] = schunk.store_string_bytes(inputs_s[r], static_cast<uint32_t>(std::strlen(inputs_s[r])));
		schunk.set_row_null(0, r, r == 5); /* row 5 ('x') is NULL */
	}
	uint16_t out_sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	auto run_sql_like = [&](const char *pat, std::vector<uint16_t> expected_rows) {
		using yaap::core::BoundExprDesc;
		using yaap::core::ExprProgram;
		using yaap::core::FunctionRegistry;
		using yaap::core::LogicalType;
		using yaap::core::MakeStepOperand;
		using yaap::core::NativeKernelId;
		using yaap::core::SerializedExprStep;
		using yaap::core::StepKind;
		using yaap::core::StepOperand;

		constexpr uint8_t kS = static_cast<uint8_t>(ExprEvalScratchState::kScratchSlotBase);
		ExprProgram prog;
		const uint16_t fn_like = prog.AddFuncBinding(FunctionRegistry::Instance().MakeNativeBoundFunction(
			NativeKernelId::kStrLike, "like", {LogicalType::Varchar(), LogicalType::Varchar()},
			LogicalType::Boolean()));
		const uint32_t plen = static_cast<uint32_t>(std::strlen(pat));
		SerializedExprStep s_pat{};
		s_pat.kind = StepKind::CONST_BYTES;
		s_pat.out = MakeStepOperand(kS + 0, LogicalType::Varchar());
		s_pat.const_len = plen;
		s_pat.const_offset = plen > 0 ? prog.AppendConstBytes(pat, plen) : 0;
		prog.AppendStep(s_pat);

		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(kS + 0, LogicalType::Varchar())};
		SerializedExprStep s_like{};
		s_like.kind = StepKind::CALL_SCALAR;
		s_like.func_binding_idx = fn_like;
		s_like.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		prog.AppendStep(s_like, &args);
		prog.exprs.push_back(BoundExprDesc{0, 2, static_cast<uint8_t>(kS + 1), 0, 0});

		ExprEvalScratchState st{};
		st.Init(nullptr, prog);
		ExecCtx ctx{};
		const uint16_t n = EvalExprProgramSelect(ctx, schunk, st, out_sel);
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
	using pg_yaap::pipeline::EvalExprProgramSelect;
	using pg_yaap::pipeline::ExecCtx;
	using pg_yaap::pipeline::ExprEvalScratchState;
	using yaap::core::BoundExprDesc;
	using yaap::core::CmpKind;
	using yaap::core::ExprProgram;
	using yaap::core::FunctionRegistry;
	using yaap::core::KernelBindData;
	using yaap::core::LogicalType;
	using yaap::core::MakeStepOperand;
	using yaap::core::NativeKernelId;
	using yaap::core::NumericWideInt;
	using yaap::core::PhysicalType;
	using yaap::core::SerializedExprStep;
	using yaap::core::StepKind;
	using yaap::core::StepOperand;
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

	/* 4. Native bank selection: UINT8, INT16, UINT32 (>2^31 unsigned order), FLOAT32 */
	Chunk fchunk;
	fchunk.count = 3;
	fchunk.uint8_columns[0][0] = 65; fchunk.uint8_columns[0][1] = 250; fchunk.uint8_columns[0][2] = 66;
	fchunk.int16_columns[1][0] = -10; fchunk.int16_columns[1][1] = 5; fchunk.int16_columns[1][2] = 20;
	fchunk.uint32_columns[2][0] = 10u; fchunk.uint32_columns[2][1] = 3000000000u; fchunk.uint32_columns[2][2] = 2000000000u;
	fchunk.float32_columns[3][0] = 1.0f; fchunk.float32_columns[3][1] = 5.5f; fchunk.float32_columns[3][2] = 2.5f;

	constexpr uint8_t kS = static_cast<uint8_t>(ExprEvalScratchState::kScratchSlotBase);
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	const uint16_t fn_u8 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpU8, "gt", {LogicalType::Boolean(), LogicalType::Boolean()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
	const uint16_t fn_i16 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI16, "ge", {LogicalType::Smallint(), LogicalType::Smallint()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GE)));
	const uint16_t fn_u32 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpU32, "gt", {LogicalType::UInteger(), LogicalType::UInteger()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));
	const uint16_t fn_f32 = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpF32, "gt", {LogicalType::Real(), LogicalType::Real()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GT)));

	auto add_cmp_const = [&](uint16_t fn_idx, StepKind ckind, uint64_t imm, uint8_t in_slot,
							 LogicalType arg_lt, CmpKind cmp_kind, uint8_t scratch_off) {
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		SerializedExprStep cs{};
		cs.kind = ckind;
		cs.out = MakeStepOperand(kS + scratch_off, arg_lt);
		cs.imm_u64 = imm;
		prog.AppendStep(cs);

		std::vector<StepOperand> args{
			MakeStepOperand(in_slot, arg_lt),
			MakeStepOperand(kS + scratch_off, arg_lt)};
		SerializedExprStep cmp{};
		cmp.kind = StepKind::CALL_SCALAR;
		cmp.func_binding_idx = fn_idx;
		cmp.out = MakeStepOperand(kS + scratch_off + 1, LogicalType::Boolean());
		cmp.bind_data = KernelBindData::Cmp(cmp_kind);
		prog.AppendStep(cmp, &args);
		prog.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + scratch_off + 1), 0, 0});
	};

	float f_thresh = 2.0f;
	uint32_t f_bits = 0;
	std::memcpy(&f_bits, &f_thresh, sizeof(float));
	add_cmp_const(fn_u8, StepKind::CONST_UINT8, 100, 0, LogicalType::Boolean(), CmpKind::GT, 0);
	add_cmp_const(fn_i16, StepKind::CONST_INT16, 0, 1, LogicalType::Smallint(), CmpKind::GE, 2);
	add_cmp_const(fn_u32, StepKind::CONST_UINT32, 2500000000u, 2, LogicalType::UInteger(), CmpKind::GT, 4);
	add_cmp_const(fn_f32, StepKind::CONST_FLOAT32, f_bits, 3, LogicalType::Real(), CmpKind::GT, 6);

	ExprEvalScratchState st{};
	st.Init(nullptr, prog);
	ExecCtx ctx{};
	uint16_t sel[pg_yaap::DEFAULT_CHUNK_SIZE];
	const uint16_t matched = EvalExprProgramSelect(ctx, fchunk, st, sel);
	assert(matched == 1 && sel[0] == 1);
}

static void
TestSelfContainedDictionaryOps()
{
	using yaap::core::PhysicalType;

	/* Self-contained dictionary: dict_size (6, including synthetic NULL at 5) > count (4). */
	Chunk chunk;
	chunk.count = 4;
	const char *dict_strs[5] = {"TRUCK", "RAIL", "MAIL", "SHIP", "LONG_CARRIER_NAME_X"};
	for (uint16_t d = 0; d < 5; ++d)
	{
		chunk.string_columns[0][d] = chunk.store_string_bytes(
			dict_strs[d], static_cast<uint32_t>(std::strlen(dict_strs[d])));
		chunk.set_row_null(0, d, d == 2); /* dict entry 2 is NULL too */
	}
	/* Synthetic NULL entry at dict_size - 1 = 5. */
	chunk.string_columns[0][5] = pg_yaap::VecStringRef{0, 0, 0};
	chunk.set_null(0, 5);
	const uint16_t s_codes[4] = {4, 5, 0, 2};
	chunk.set_string_dictionary(0, 0, s_codes, 4, 6);
	assert(chunk.has_dict_bit(0) && !chunk.has_dict_bit(1));
	assert(!chunk.any_cross_slot_dict);

	/* Self-contained int32 dictionary on slot 1 (no nulls). */
	chunk.int32_columns[1][0] = 65; /* 'A' */
	chunk.int32_columns[1][1] = 82; /* 'R' */
	chunk.int32_columns[1][2] = 78; /* 'N' */
	for (uint16_t d = 0; d < 3; ++d)
		chunk.set_valid(1, d);
	const uint16_t i_codes[4] = {1, 0, 2, 1};
	chunk.set_int32_dictionary(1, 1, i_codes, 4, 3);
	assert(chunk.has_dict_bit(0) && chunk.has_dict_bit(1) && !chunk.has_dict_bit(2));
	assert(chunk.has_any_dictionary() && chunk.has_any_dictionary_on_slot(0) && chunk.has_any_dictionary_on_slot(1));
	assert(!chunk.any_cross_slot_dict);

	/* Ensure stale bits past dict_size on validity[1] don't fool column_has_nulls(). */
	chunk.set_null(1, 3);
	assert(!chunk.column_has_nulls(1, chunk.count));
	assert(chunk.column_has_nulls(0, chunk.count));

	/* Verify is_null() does not infinitely recurse when source_slot == slot. */
	assert(!chunk.is_null(0, 0));
	assert(chunk.is_null(0, 1));
	assert(!chunk.is_null(0, 2));
	assert(chunk.is_null(0, 3));
	assert(std::memcmp(chunk.get_string_ptr(0, 0), "LONG_CARRIER_NAME_X", 19) == 0);
	assert(std::memcmp(chunk.get_string_ptr(0, 2), "TRUCK", 5) == 0);

	auto sview = chunk.vector_view(0, PhysicalType::STRING);
	assert(sview.encoding == pg_yaap::VecEncodingKind::DICTIONARY);
	assert(sview.source_slot == 0 && sview.dict_size == 6);
	auto iview = chunk.vector_view(1, PhysicalType::INT32);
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
	cross.set_valid(2, 0);
	cross.set_valid(2, 1);
	cross.set_null(2, 2);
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
	using namespace yaap::core;

	/* 6 logical rows over a 5-entry self-contained string dictionary (entry 4 = NULL)
	 * and a 4-entry self-contained int32 dictionary (entry 3 = NULL). */
	Chunk chunk;
	chunk.count = 6;
	const char *dict_s[4] = {"AIR", "AIR REG", "TRUCK_LONG_VALUE", "RAIL"};
	for (uint16_t d = 0; d < 4; ++d)
	{
		chunk.string_columns[0][d] = chunk.store_string_bytes(
			dict_s[d], static_cast<uint32_t>(std::strlen(dict_s[d])));
		chunk.set_valid(0, d);
	}
	chunk.string_columns[0][4] = pg_yaap::VecStringRef{0, 0, 0};
	chunk.set_null(0, 4);
	const uint16_t s_codes[6] = {0, 1, 2, 4, 3, 2};
	chunk.set_string_dictionary(0, 0, s_codes, 6, 5);

	chunk.int32_columns[1][0] = 10;
	chunk.int32_columns[1][1] = 20;
	chunk.int32_columns[1][2] = 30;
	chunk.int32_columns[1][3] = 0;
	chunk.set_valid(1, 0);
	chunk.set_valid(1, 1);
	chunk.set_valid(1, 2);
	chunk.set_null(1, 3);
	const uint16_t i_codes[6] = {0, 1, 2, 1, 3, 0};
	chunk.set_int32_dictionary(1, 1, i_codes, 6, 4);

	constexpr uint8_t kS = static_cast<uint8_t>(ExprEvalScratchState::kScratchSlotBase);
	const FunctionRegistry &freg = FunctionRegistry::Instance();
	ExprProgram prog;
	const uint16_t fn_str_eq = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpStrEqNe, "eq", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::EQ)));
	const uint16_t fn_not = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()}, LogicalType::Boolean()));
	const uint16_t fn_like = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kStrLike, "like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean()));
	const uint16_t fn_i32_ge = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kCmpI32, "ge", {LogicalType::Integer(), LogicalType::Integer()},
		LogicalType::Boolean(), KernelBindData::Cmp(CmpKind::GE)));
	const uint16_t fn_not_null = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kIsNotNull, "is_not_null", {LogicalType::Integer()},
		LogicalType::Boolean()));
	const uint16_t fn_is_null = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kIsNull, "is_null", {LogicalType::Varchar()},
		LogicalType::Boolean()));
	const uint16_t fn_prefix_like = prog.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kStrPrefixLike, "prefix_like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean()));

	auto append_str_const = [&](uint8_t out_slot, const char *lit) {
		const uint32_t len = static_cast<uint32_t>(std::strlen(lit));
		const uint32_t off = prog.AppendConstBytes(lit, len);
		SerializedExprStep cs{};
		cs.kind = StepKind::CONST_BYTES;
		cs.out = MakeStepOperand(out_slot, LogicalType::Varchar());
		cs.const_offset = off;
		cs.const_len = len;
		prog.AppendStep(cs);
	};

	/* Predicates exercised over dictionary-encoded columns:
	 * 0: NOT (s0 = 'AIR')              -> row 0 False, row 3 NULL->UNKNOWN, rows {1,2,4,5} True
	 * 1: s0 LIKE '%_LONG_%'            -> rows {2,5} True, row 3 UNKNOWN, others False
	 * 2: i1 >= 10 AND i1 IS NOT NULL   -> row 4 False, row 0/1/2/3/5 True
	 * 3: s0 LIKE 'TRUCK%VALUE'         -> rows {2,5} True
	 * Combined surviving rows MUST be {2, 5}. */
	{
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		append_str_const(kS + 0, "AIR");
		std::vector<StepOperand> eq_args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(kS + 0, LogicalType::Varchar())};
		SerializedExprStep eq{};
		eq.kind = StepKind::CALL_SCALAR;
		eq.func_binding_idx = fn_str_eq;
		eq.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		eq.bind_data = KernelBindData::Cmp(CmpKind::EQ);
		prog.AppendStep(eq, &eq_args);

		std::vector<StepOperand> not_args{MakeStepOperand(kS + 1, LogicalType::Boolean())};
		SerializedExprStep bnot{};
		bnot.kind = StepKind::CALL_SCALAR;
		bnot.func_binding_idx = fn_not;
		bnot.out = MakeStepOperand(kS + 2, LogicalType::Boolean());
		prog.AppendStep(bnot, &not_args);
		prog.exprs.push_back(BoundExprDesc{first, 3, static_cast<uint8_t>(kS + 2), 0, 0});
	}
	{
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		append_str_const(kS + 3, "%_LONG_%");
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(kS + 3, LogicalType::Varchar())};
		SerializedExprStep lk{};
		lk.kind = StepKind::CALL_SCALAR;
		lk.func_binding_idx = fn_like;
		lk.out = MakeStepOperand(kS + 4, LogicalType::Boolean());
		prog.AppendStep(lk, &args);
		prog.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + 4), 0, 0});
	}
	{
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		SerializedExprStep ci{};
		ci.kind = StepKind::CONST_INT32;
		ci.out = MakeStepOperand(kS + 5, LogicalType::Integer());
		ci.imm_u64 = 10;
		prog.AppendStep(ci);

		std::vector<StepOperand> args{
			MakeStepOperand(1, LogicalType::Integer()),
			MakeStepOperand(kS + 5, LogicalType::Integer())};
		SerializedExprStep ge{};
		ge.kind = StepKind::CALL_SCALAR;
		ge.func_binding_idx = fn_i32_ge;
		ge.out = MakeStepOperand(kS + 6, LogicalType::Boolean());
		ge.bind_data = KernelBindData::Cmp(CmpKind::GE);
		prog.AppendStep(ge, &args);
		prog.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + 6), 0, 0});
	}
	{
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		std::vector<StepOperand> args{MakeStepOperand(1, LogicalType::Integer())};
		SerializedExprStep nn{};
		nn.kind = StepKind::CALL_SCALAR;
		nn.func_binding_idx = fn_not_null;
		nn.out = MakeStepOperand(kS + 7, LogicalType::Boolean());
		prog.AppendStep(nn, &args);
		prog.exprs.push_back(BoundExprDesc{first, 1, static_cast<uint8_t>(kS + 7), 0, 0});
	}
	{
		const uint16_t first = static_cast<uint16_t>(prog.steps.size());
		append_str_const(kS + 8, "TRUCK%VALUE");
		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(kS + 8, LogicalType::Varchar())};
		SerializedExprStep lk{};
		lk.kind = StepKind::CALL_SCALAR;
		lk.func_binding_idx = fn_like;
		lk.out = MakeStepOperand(kS + 9, LogicalType::Boolean());
		prog.AppendStep(lk, &args);
		prog.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + 9), 0, 0});
	}

	PhysicalFilter filter(InvalidDsaPointer, std::move(prog));
	ExecCtx ctx{};
	auto st = filter.GetOperatorState(ctx);
	const auto res = filter.ExecuteInPlace(ctx, chunk, *st);
	assert(res == OperatorResultType::HAVE_MORE_OUTPUT);
	assert(chunk.has_selection && chunk.logical_count() == 2);
	assert(chunk.sel.row_ids[0] == 2 && chunk.sel.row_ids[1] == 5);
	assert(std::memcmp(chunk.get_string_ptr(0, 2), "TRUCK_LONG_VALUE", 16) == 0);
	assert(chunk.get_int32(1, 2) == 30 && chunk.get_int32(1, 5) == 10);

	/* Chained filter on SelectionVector + dictionary: PREFIX_LIKE('TRUCK_L') & NOT (s0 IS NULL) */
	ExprProgram prog2;
	prog2.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kStrPrefixLike, "prefix_like", {LogicalType::Varchar(), LogicalType::Varchar()},
		LogicalType::Boolean()));
	prog2.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kIsNull, "is_null", {LogicalType::Varchar()},
		LogicalType::Boolean()));
	prog2.AddFuncBinding(freg.MakeNativeBoundFunction(
		NativeKernelId::kBoolNot, "not", {LogicalType::Boolean()},
		LogicalType::Boolean()));
	(void) fn_is_null;
	(void) fn_prefix_like;
	{
		const uint32_t off = prog2.AppendConstBytes("TRUCK_L", 7);
		SerializedExprStep cs{};
		cs.kind = StepKind::CONST_BYTES;
		cs.out = MakeStepOperand(kS + 0, LogicalType::Varchar());
		cs.const_offset = off;
		cs.const_len = 7;
		prog2.AppendStep(cs);

		std::vector<StepOperand> args{
			MakeStepOperand(0, LogicalType::Varchar()),
			MakeStepOperand(kS + 0, LogicalType::Varchar())};
		SerializedExprStep px{};
		px.kind = StepKind::CALL_SCALAR;
		px.func_binding_idx = 0;
		px.out = MakeStepOperand(kS + 1, LogicalType::Boolean());
		prog2.AppendStep(px, &args);
		prog2.exprs.push_back(BoundExprDesc{0, 2, static_cast<uint8_t>(kS + 1), 0, 0});
	}
	{
		const uint16_t first = static_cast<uint16_t>(prog2.steps.size());
		std::vector<StepOperand> args{MakeStepOperand(0, LogicalType::Varchar())};
		SerializedExprStep isn{};
		isn.kind = StepKind::CALL_SCALAR;
		isn.func_binding_idx = 1;
		isn.out = MakeStepOperand(kS + 2, LogicalType::Boolean());
		prog2.AppendStep(isn, &args);

		std::vector<StepOperand> nargs{MakeStepOperand(kS + 2, LogicalType::Boolean())};
		SerializedExprStep bnot{};
		bnot.kind = StepKind::CALL_SCALAR;
		bnot.func_binding_idx = 2;
		bnot.out = MakeStepOperand(kS + 3, LogicalType::Boolean());
		prog2.AppendStep(bnot, &nargs);
		prog2.exprs.push_back(BoundExprDesc{first, 2, static_cast<uint8_t>(kS + 3), 0, 0});
	}

	PhysicalFilter filter2(InvalidDsaPointer, std::move(prog2));
	auto st2 = filter2.GetOperatorState(ctx);
	const auto res2 = filter2.ExecuteInPlace(ctx, chunk, *st2);
	assert(res2 == OperatorResultType::HAVE_MORE_OUTPUT);
	assert(chunk.has_selection && chunk.logical_count() == 2);
	assert(chunk.sel.row_ids[0] == 2 && chunk.sel.row_ids[1] == 5);
	assert(std::memcmp(chunk.get_string_ptr(0, 5), "TRUCK_LONG_VALUE", 16) == 0);
	assert(chunk.get_int32(1, 5) == 10);
}

static void
TestLargeToastStringAndCoreHostAllocator()
{
	/* 1. >16 MB TOAST varlena payload (20 MiB) must succeed without std::length_error
	 *    and round-trip bit-exact through DataChunk::store_string_bytes(). */
	constexpr uint32_t kLargeLen = 20u * 1024u * 1024u;
	static_assert(pg_yaap::kMaxDataChunkStringBytes == 0x3fffffffu,
		"kMaxDataChunkStringBytes must match PostgreSQL MaxAllocSize (1 GiB - 1)");
	std::vector<char> payload(kLargeLen);
	for (uint32_t i = 0; i < kLargeLen; ++i)
		payload[i] = static_cast<char>('A' + (i % 26));

	Chunk chunk;
	chunk.count = 2;
	chunk.string_columns[0][0] = chunk.store_string_bytes(payload.data(), kLargeLen);
	assert(chunk.string_budget_reached());
	/* Above 16 MiB, ChunkByteArena must not 2x double to 40 MiB. */
	assert(chunk.string_arena.capacity() <= kLargeLen + 64u * 1024u);
	chunk.string_columns[0][1] = chunk.store_string_bytes("tail_marker", 11);
	assert(chunk.string_arena.capacity() <= kLargeLen + 4u * 1024u * 1024u + 64u * 1024u);
	assert(chunk.get_string_ref(0, 0).len == kLargeLen);
	assert(std::memcmp(chunk.get_string_ptr(0, 0), payload.data(), kLargeLen) == 0);
	assert(chunk.get_string_ref(0, 1).len == 11);
	assert(std::memcmp(chunk.get_string_ptr(0, 1), "tail_marker", 11) == 0);
	/* reset_lightweight() must release transient >4 MiB TOAST buffers immediately. */
	chunk.reset_lightweight();
	assert(chunk.string_arena.capacity() == 0 && !chunk.string_budget_reached());
	/* Normal <=4 MiB string arenas remain cached across reset_lightweight(). */
	std::vector<char> medium(64u * 1024u, 'm');
	chunk.string_columns[0][0] = chunk.store_string_bytes(medium.data(), static_cast<uint32_t>(medium.size()));
	const size_t retained_cap = chunk.string_arena.capacity();
	assert(retained_cap >= medium.size() && !chunk.string_budget_reached());
	chunk.reset_lightweight();
	assert(chunk.string_arena.capacity() == retained_cap);

	/* 2. ExprProgram / CoreHostVector must route allocations through
	 *    GetDefaultChunkAllocatorOps() (PgChunkAllocatorOps -> MemoryContextAllocAligned). */
	const size_t before_calls = g_mock_aligned_alloc_calls;
	{
		yaap::core::ExprProgram prog;
		yaap::core::SerializedExprStep step{};
		step.kind = yaap::core::StepKind::CONST_INT64;
		step.imm_u64 = 42;
		for (int i = 0; i < 64; ++i)
			prog.AppendStep(step);
		prog.AppendConstBytes("host_arena_backed_const", 23);
	}
	assert(g_mock_aligned_alloc_calls > before_calls);
}

int
main()
{
	pg_yaap::RegisterPgChunkAllocator();
	TestFootprintAndSimdAlignment();
	TestValidityMaskOps();
	TestConstantAndSelectionVectors();
	TestVectorizedKleeneFilterAndLazyChaining();
	TestBitmaskAndGenericCompareBitExact();
	TestNineBankUnifiedDictionaryAndConstants();
	TestSelfContainedDictionaryOps();
	TestDictionaryFilterDomain();
	TestLargeToastStringAndCoreHostAllocator();
	return 0;
}
