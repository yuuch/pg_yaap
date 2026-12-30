/*
 * tests/executor_infra_unit.cpp
 *
 * Dedicated C++ unit tests for consolidated Executor infrastructure:
 *   1. row_store/row_copy.hpp: CopyFixedRow, RelocateStringRefs,
 *      CopyGroupColumns, CopyAggregateState, and CopyRowWithHeap (inline <=12B
 *      strings, out-of-line >12B heap strings with heap offset relocation,
 *      validity bit preservation, and MIN_STRING / SUM_INT64 aggregate state
 *      preservation & heap relocation).
 *   2. functions/kernels/agg_state_kernels.hpp: CountStateOps, Int64SumStateOps,
 *      Int64MinMaxOps, and DecimalSumStateOps (including 192-bit intermediate
 *      overflow cancellation and 128-bit finalize overflow rejection).
 *   3. runtime/execution_slots.hpp & common/pipeline_types.hpp: strict
 *      separation of ExecCtx::task_index vs ExecCtx::partial_slot_index.
 *   4. runtime/plan/compiled_plan_header.hpp & operator_descriptor.hpp:
 *      PackHeapRowRef / UnpackHeapRowRef round-trip and CompiledPlanHeader ABI.
 */

#include <cassert>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "common/dsa_allocation.hpp"
#include "common/pipeline_types.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "row_store/row_copy.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "runtime/dsm_control.hpp"
#include "runtime/execution_slots.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/runtime_dsm.hpp"

using namespace pg_yaap::pipeline;
using yaap::core::NumericWideInt;
using yaap::core::TdcStringRef;
using yaap::core::WideIntFromInt64;


/*
 * Minimal PostgreSQL C runtime stubs for standalone unit testing (outside a
 * live postgres backend process).
 */
sigjmp_buf *PG_exception_stack = nullptr;
ErrorContextCallback *error_context_stack = nullptr;
MemoryContext CurrentMemoryContext = nullptr;
MemoryContext ErrorContext = nullptr;
MemoryContext TopMemoryContext = nullptr;
volatile uint32 InterruptHoldoffCount = 0;
volatile uint32 QueryCancelHoldoffCount = 0;

static MemoryContextData g_fake_top_mcxt{};
static MemoryContextData g_fake_error_mcxt{};
static MemoryContextData g_fake_edata_mcxt{};
static MemoryContext g_stub_deleted_mcxt = nullptr;
static MemoryContext g_stub_reparented_mcxt = nullptr;
static MemoryContext g_stub_reparented_parent = nullptr;
static MemoryContext g_stub_copy_seen_mcxt = nullptr;
static bool g_stub_copy_error_oom = false;
static int g_stub_elevel = 0;
static int g_stub_last_sqlstate = 0;
static int g_stub_flush_count = 0;
static ErrorData *g_stub_rethrown_edata = nullptr;

extern "C" {

MemoryContext AllocSetContextCreateInternal(MemoryContext, const char *, Size, Size, Size)
{
	return &g_fake_edata_mcxt;
}
#if PG_VERSION_NUM >= 160000
MemoryContext GetMemoryChunkContext(void *ptr)
{
	return ptr != nullptr ? &g_fake_edata_mcxt : nullptr;
}
#endif
void MemoryContextSetParent(MemoryContext context, MemoryContext new_parent)
{
	g_stub_reparented_mcxt = context;
	g_stub_reparented_parent = new_parent;
}
void MemoryContextDelete(MemoryContext context) { g_stub_deleted_mcxt = context; }
ErrorData *CopyErrorData(void)
{
	g_stub_copy_seen_mcxt = CurrentMemoryContext;
	if (g_stub_copy_error_oom)
	{
		g_stub_elevel = ERROR;
		g_stub_last_sqlstate = ERRCODE_OUT_OF_MEMORY;
		CurrentMemoryContext = ErrorContext;
		siglongjmp(*PG_exception_stack, 1);
	}
	ErrorData *ed = nullptr;
#if PG_VERSION_NUM >= 160000
	ed = static_cast<ErrorData *>(std::calloc(1, sizeof(ErrorData)));
#else
	g_fake_edata_mcxt.type = T_AllocSetContext;
	{
		char *raw = static_cast<char *>(std::calloc(1, MAXALIGN(sizeof(MemoryContext)) + sizeof(ErrorData)));
		if (raw != nullptr)
		{
			ed = reinterpret_cast<ErrorData *>(raw + MAXALIGN(sizeof(MemoryContext)));
			*(reinterpret_cast<MemoryContext *>(reinterpret_cast<char *>(ed) - sizeof(void *))) = &g_fake_edata_mcxt;
		}
	}
#endif
	if (ed != nullptr)
	{
		ed->elevel = ERROR;
		ed->sqlerrcode = g_stub_last_sqlstate != 0
			? g_stub_last_sqlstate
			: ERRCODE_DIVISION_BY_ZERO;
		ed->assoc_context = CurrentMemoryContext;
	}
	return ed;
}
int geterrcode(void) { return g_stub_last_sqlstate != 0 ? g_stub_last_sqlstate : ERRCODE_INTERNAL_ERROR; }
void FlushErrorState(void) { ++g_stub_flush_count; }
void FreeErrorData(ErrorData *edata)
{
	if (edata == nullptr)
		return;
#if PG_VERSION_NUM >= 160000
	std::free(edata);
#else
	std::free(reinterpret_cast<char *>(edata) - MAXALIGN(sizeof(MemoryContext)));
#endif
}
void ReThrowError(ErrorData *edata)
{
	g_stub_rethrown_edata = edata;
	g_stub_last_sqlstate = edata != nullptr ? edata->sqlerrcode : 0;
	CurrentMemoryContext = ErrorContext;
	if (PG_exception_stack != nullptr)
		siglongjmp(*PG_exception_stack, 1);
	std::abort();
}
void pg_re_throw(void)
{
	if (PG_exception_stack != nullptr)
		siglongjmp(*PG_exception_stack, 1);
	std::abort();
}
void *MemoryContextAlloc(MemoryContext, Size size) { return std::malloc(size ? size : 1); }
void *MemoryContextAllocExtended(MemoryContext, Size size, int flags)
{
	if (flags & MCXT_ALLOC_ZERO)
		return std::calloc(1, size ? size : 1);
	return std::malloc(size ? size : 1);
}
void *MemoryContextAllocAligned(MemoryContext, Size size, Size alignto, int flags)
{
	const size_t align = alignto < sizeof(void *) ? sizeof(void *) : alignto;
	const size_t rounded = ((size ? size : 1) + align - 1) & ~(align - 1);
	void *ptr = nullptr;
	if (posix_memalign(&ptr, align, rounded) != 0)
		return (flags & MCXT_ALLOC_NO_OOM) ? nullptr : (std::abort(), nullptr);
	if (flags & MCXT_ALLOC_ZERO)
		std::memset(ptr, 0, rounded);
	return ptr;
}
void pfree(void *ptr) { std::free(ptr); }

bool
errstart(int elevel, const char *domain)
{
	(void) domain;
	g_stub_elevel = elevel;
	if (elevel >= ERROR)
	{
		if (PG_exception_stack == nullptr)
			std::abort();
		return true;
	}
	return false;
}

bool
errstart_cold(int elevel, const char *domain)
{
	return errstart(elevel, domain);
}

void
errfinish(const char *filename, int lineno, const char *funcname)
{
	(void) filename;
	(void) lineno;
	(void) funcname;
	if (g_stub_elevel >= ERROR)
	{
		CurrentMemoryContext = ErrorContext;
		if (PG_exception_stack != nullptr)
			siglongjmp(*PG_exception_stack, 1);
		std::abort();
	}
}

int
errcode(int sqlerrcode)
{
	g_stub_last_sqlstate = sqlerrcode;
	return 0;
}

int
errmsg(const char *fmt, ...)
{
	(void) fmt;
	return 0;
}

int
errmsg_internal(const char *fmt, ...)
{
	(void) fmt;
	return 0;
}

void
#if PG_VERSION_NUM >= 160000
ExceptionalCondition(const char *conditionName,
                     const char *fileName,
                     int lineNumber)
#else
ExceptionalCondition(const char *conditionName,
                     const char *errorType,
                     const char *fileName,
                     int lineNumber)
#endif
{
#if PG_VERSION_NUM < 160000
	(void) errorType;
#endif
	(void) conditionName;
	(void) fileName;
	(void) lineNumber;
	std::abort();
}

dsa_pointer
dsa_allocate_extended(dsa_area *area, Size size, int flags)
{
	(void) area;
	(void) size;
	(void) flags;
	std::abort();
}

#undef vsnprintf
#undef snprintf

int
pg_vsnprintf(char *str, size_t count, const char *fmt, va_list args)
{
	return ::vsnprintf(str, count, fmt, args);
}

int
pg_snprintf(char *str, size_t count, const char *fmt, ...)
{
	va_list args;
	va_start(args, fmt);
	const int n = ::vsnprintf(str, count, fmt, args);
	va_end(args);
	return n;
}

int
s_lock(volatile slock_t *lock, const char *file, int line, const char *func)
{
	(void) file;
	(void) line;
	(void) func;
	if (lock != nullptr)
		*lock = 1;
	return 0;
}

}  // extern "C"

namespace {

static std::vector<uint8_t>
AllocStandaloneTdc(const TupleDataLayout *layout,
                   uint32_t row_capacity,
                   uint32_t heap_capacity,
                   TupleDataCollection *&out_tdc)
{
	const size_t bytes = TupleDataCollectionAllocSize(
		row_capacity, layout->row_width, heap_capacity);
	std::vector<uint8_t> buf(bytes, 0);
	out_tdc = reinterpret_cast<TupleDataCollection *>(buf.data());
	TupleDataCollectionInit(out_tdc, row_capacity, layout->row_width,
	                        InvalidDsaPointer, heap_capacity);
	return buf;
}

static TdcStringRef
WriteStringIntoTdc(TupleDataCollection *tdc, const std::string &s)
{
	TdcStringRef ref{};
	const bool ok = TupleDataCollectionStoreStringBytes(
		tdc, s.data(), static_cast<uint32_t>(s.size()), &ref);
	assert(ok);
	return ref;
}

static std::string
ReadStringFromTdc(const TupleDataCollection *tdc, const TdcStringRef &ref)
{
	if (ref.len == 0)
		return {};
	const char *base = reinterpret_cast<const char *>(TupleDataCollectionHeapConst(tdc));
	const char *ptr = yaap::core::TdcStringRefDataPtr(ref, base);
	assert(ptr != nullptr);
	return std::string(ptr, ref.len);
}

static void
SetColumnNullBit(const TupleDataLayout *layout, uint8_t *row, uint16_t col)
{
	assert(layout->validity_width > 0 && col < layout->column_count);
	uint8_t *bitmap = row + TupleDataLayoutValidityOffset(layout);
	bitmap[col >> 3] |= static_cast<uint8_t>(1u << (col & 7u));
}

static void
TestRowCopyPrimitives()
{
	TupleDataLayoutSpec spec{};
	TupleDataLayoutInit(&spec);
	const uint16_t c_i64 = TupleDataLayoutAppendColumn(
		&spec, TdcColumnKind::INT64, 0, 0, 0);
	const uint16_t c_s_inline = TupleDataLayoutAppendColumn(
		&spec, TdcColumnKind::STRING_REF, 1, 0, 0);
	const uint16_t c_s_long = TupleDataLayoutAppendColumn(
		&spec, TdcColumnKind::STRING_REF, 2, 0, 0);
	const uint16_t a_sum = TupleDataLayoutAppendAggregate(
		&spec, TdcAggKind::SUM_INT64, 3, 0);
	const uint16_t a_min_str = TupleDataLayoutAppendAggregate(
		&spec, TdcAggKind::MIN_STRING, 4, 0,
		yaap::core::PhysicalType::STRING, yaap::core::PhysicalType::STRING);
	assert(c_i64 == 0 && c_s_inline == 1 && c_s_long == 2);
	assert(a_sum == 0 && a_min_str == 1);
	TupleDataLayoutSeal(&spec);
	TupleDataLayoutEnableValidity(&spec);

	const uint32_t layout_bytes = TupleDataLayoutSerializedBytes(spec);
	alignas(64) std::vector<uint8_t> layout_buf(layout_bytes, 0);
	TupleDataLayoutSerializeTo(spec, layout_buf.data(), layout_bytes);
	const auto *layout = reinterpret_cast<const TupleDataLayout *>(layout_buf.data());

	TupleDataCollection *src_tdc = nullptr;
	TupleDataCollection *dst_tdc = nullptr;
	auto src_buf = AllocStandaloneTdc(layout, 8, 1024, src_tdc);
	auto dst_buf = AllocStandaloneTdc(layout, 8, 1024, dst_tdc);

	/* Pre-populate destination heap with 37 bytes so relocated offsets differ from source! */
	{
		TdcStringRef dummy_ref{};
		const std::string dummy_pad(37, 'P');
		assert(TupleDataCollectionStoreStringBytes(
			dst_tdc, dummy_pad.data(), static_cast<uint32_t>(dummy_pad.size()), &dummy_ref));
		assert(pg_atomic_read_u32(&dst_tdc->heap_used) == 37u);
	}

	uint8_t *src_row0 = nullptr;
	assert(TupleDataCollectionAppendRow(src_tdc, &src_row0) == 0);
	std::memset(src_row0, 0, layout->row_width);

	const int64_t kVal = 0x123456789ABCDEF0LL;
	const std::string kShort = "short_12byte";
	const std::string kLong = "long_out_of_line_payload_string_for_relocation_check";
	const std::string kAggStr = "min_string_aggregate_out_of_line_payload_value";
	std::memcpy(src_row0 + layout->columns[0].offset, &kVal, sizeof(kVal));
	const TdcStringRef ref_short = WriteStringIntoTdc(src_tdc, kShort);
	const TdcStringRef ref_long = WriteStringIntoTdc(src_tdc, kLong);
	const TdcStringRef ref_agg_str = WriteStringIntoTdc(src_tdc, kAggStr);
	std::memcpy(src_row0 + layout->columns[1].offset, &ref_short, sizeof(ref_short));
	std::memcpy(src_row0 + layout->columns[2].offset, &ref_long, sizeof(ref_long));

	yaap::core::agg_kernels::Int64SumStateOps::Init(
		src_row0 + layout->aggregates()[0].offset);
	yaap::core::agg_kernels::Int64SumStateOps::Add(
		src_row0 + layout->aggregates()[0].offset, 4200, 3);
	std::memcpy(src_row0 + layout->aggregates()[1].offset, &ref_agg_str, sizeof(ref_agg_str));

	/* 1. CopyRowWithHeap relocates both column and MIN_STRING out-of-line strings into dst_tdc heap. */
	uint8_t *dst_row0 = nullptr;
	assert(TupleDataCollectionAppendRow(dst_tdc, &dst_row0) == 0);
	CopyRowWithHeap(layout, src_tdc, src_row0, dst_tdc, dst_row0);

	/* Mutate source heap after copy to prove deep heap isolation. */
	std::memset(TupleDataCollectionHeap(src_tdc), 'X', pg_atomic_read_u32(&src_tdc->heap_used));

	int64_t got_val = 0;
	TdcStringRef got_short{};
	TdcStringRef got_long{};
	TdcStringRef got_agg_str{};
	std::memcpy(&got_val, dst_row0 + layout->columns[0].offset, sizeof(got_val));
	std::memcpy(&got_short, dst_row0 + layout->columns[1].offset, sizeof(got_short));
	std::memcpy(&got_long, dst_row0 + layout->columns[2].offset, sizeof(got_long));
	std::memcpy(&got_agg_str, dst_row0 + layout->aggregates()[1].offset, sizeof(got_agg_str));
	assert(got_val == kVal);
	assert(ReadStringFromTdc(dst_tdc, got_short) == kShort);
	assert(ReadStringFromTdc(dst_tdc, got_long) == kLong);
	assert(ReadStringFromTdc(dst_tdc, got_agg_str) == kAggStr);
	assert(got_long.heap_offset() != ref_long.heap_offset());
	assert(got_agg_str.heap_offset() != ref_agg_str.heap_offset());

	int64_t got_sum = 0;
	assert(yaap::core::agg_kernels::Int64SumStateOps::Finalize(
		dst_row0 + layout->aggregates()[0].offset, got_sum));
	assert(got_sum == 4200);

	/* 2. CopyGroupColumns + CopyAggregateState on a row with NULL long string and out-of-line MIN_STRING. */
	const std::string kAggStr2 = "second_out_of_line_min_string_aggregate_payload";
	const TdcStringRef ref_agg_str2 = WriteStringIntoTdc(src_tdc, kAggStr2);
	uint8_t *src_row1 = nullptr;
	assert(TupleDataCollectionAppendRow(src_tdc, &src_row1) == 1);
	std::memset(src_row1, 0, layout->row_width);
	const int64_t kVal2 = -999;
	std::memcpy(src_row1 + layout->columns[0].offset, &kVal2, sizeof(kVal2));
	std::memcpy(src_row1 + layout->columns[1].offset, &ref_short, sizeof(ref_short));
	SetColumnNullBit(layout, src_row1, 2);
	yaap::core::agg_kernels::Int64SumStateOps::Init(
		src_row1 + layout->aggregates()[0].offset);
	yaap::core::agg_kernels::Int64SumStateOps::Add(
		src_row1 + layout->aggregates()[0].offset, -77, 1);
	std::memcpy(src_row1 + layout->aggregates()[1].offset, &ref_agg_str2, sizeof(ref_agg_str2));

	uint8_t *dst_row1 = nullptr;
	assert(TupleDataCollectionAppendRow(dst_tdc, &dst_row1) == 1);
	std::memset(dst_row1, 0, layout->row_width);
	CopyGroupColumns(layout, src_tdc, src_row1, dst_tdc, dst_row1);
	CopyAggregateState(layout, src_tdc, src_row1, dst_tdc, dst_row1);

	std::memset(TupleDataCollectionHeap(src_tdc), 'Y', pg_atomic_read_u32(&src_tdc->heap_used));

	assert(!TupleDataLayoutColumnIsNull(layout, dst_row1, 0));
	assert(!TupleDataLayoutColumnIsNull(layout, dst_row1, 1));
	assert(TupleDataLayoutColumnIsNull(layout, dst_row1, 2));
	std::memcpy(&got_val, dst_row1 + layout->columns[0].offset, sizeof(got_val));
	assert(got_val == kVal2);
	assert(yaap::core::agg_kernels::Int64SumStateOps::Finalize(
		dst_row1 + layout->aggregates()[0].offset, got_sum));
	assert(got_sum == -77);
	TdcStringRef got_agg_str2{};
	std::memcpy(&got_agg_str2, dst_row1 + layout->aggregates()[1].offset, sizeof(got_agg_str2));
	assert(ReadStringFromTdc(dst_tdc, got_agg_str2) == kAggStr2);

	/* 3. Explicit CopyFixedRow + RelocateStringRefs and raw-heap CopyRowWithHeap into a third standalone TDC. */
	TupleDataCollection *third_tdc = nullptr;
	auto third_buf = AllocStandaloneTdc(layout, 4, 1024, third_tdc);
	uint8_t *third_row0 = nullptr;
	assert(TupleDataCollectionAppendRow(third_tdc, &third_row0) == 0);
	CopyFixedRow(layout, dst_row0, third_row0);
	RelocateStringRefs(
		layout,
		reinterpret_cast<const char *>(TupleDataCollectionHeapConst(dst_tdc)),
		third_tdc,
		third_row0);
	TdcStringRef third_long{};
	std::memcpy(&third_long, third_row0 + layout->columns[2].offset, sizeof(third_long));
	assert(third_long.heap_offset() == 0u);
	assert(ReadStringFromTdc(third_tdc, third_long) == kLong);

	uint8_t *third_row1 = nullptr;
	assert(TupleDataCollectionAppendRow(third_tdc, &third_row1) == 1);
	CopyRowWithHeap(
		layout,
		reinterpret_cast<const char *>(TupleDataCollectionHeapConst(dst_tdc)),
		dst_row0,
		third_tdc,
		third_row1);
	TdcStringRef third_row1_long{};
	TdcStringRef third_row1_agg{};
	std::memcpy(&third_row1_long, third_row1 + layout->columns[2].offset, sizeof(third_row1_long));
	std::memcpy(&third_row1_agg, third_row1 + layout->aggregates()[1].offset, sizeof(third_row1_agg));
	assert(ReadStringFromTdc(third_tdc, third_row1_long) == kLong);
	assert(ReadStringFromTdc(third_tdc, third_row1_agg) == kAggStr);
}

static void
TestAggStateKernels()
{
	using namespace yaap::core::agg_kernels;

	/* CountStateOps: UB-free two's-complement accumulation & combine. */
	alignas(8) uint8_t c1[CountStateOps::kStateSize]{};
	alignas(8) uint8_t c2[CountStateOps::kStateSize]{};
	CountStateOps::Init(c1);
	CountStateOps::Init(c2);
	CountStateOps::Add(c1, 150);
	CountStateOps::Add(c2, 275);
	CountStateOps::Combine(c1, c2);
	assert(CountStateOps::Finalize(c1) == 425);

	/* Int64SumStateOps: empty NULL vs non-empty sum + two's-complement wrap safety. */
	alignas(8) uint8_t s1[Int64SumStateOps::kStateSize]{};
	alignas(8) uint8_t s2[Int64SumStateOps::kStateSize]{};
	Int64SumStateOps::Init(s1);
	Int64SumStateOps::Init(s2);
	int64_t out_i64 = 123;
	assert(!Int64SumStateOps::Finalize(s1, out_i64));
	Int64SumStateOps::Add(s1, std::numeric_limits<int64_t>::max(), 1);
	Int64SumStateOps::Add(s1, 10, 1); /* intermediate unsigned wrap */
	Int64SumStateOps::Add(s2, -20, 1);
	Int64SumStateOps::Combine(s1, s2);
	assert(Int64SumStateOps::Finalize(s1, out_i64));
	assert(out_i64 == std::numeric_limits<int64_t>::max() - 10);

	/* Int64MinMaxOps: with-flag and sentinel variants. */
	alignas(8) uint8_t mm1[Int64MinMaxOps::kWithFlagStateSize]{};
	Int64MinMaxOps::InitWithFlag(mm1);
	assert(!Int64MinMaxOps::FinalizeWithFlag(mm1, out_i64));
	Int64MinMaxOps::UpdateWithFlag(mm1, 42, /*is_max=*/false);
	Int64MinMaxOps::UpdateWithFlag(mm1, -17, /*is_max=*/false);
	Int64MinMaxOps::UpdateWithFlag(mm1, 99, /*is_max=*/false);
	assert(Int64MinMaxOps::FinalizeWithFlag(mm1, out_i64) && out_i64 == -17);

	/* DecimalSumStateOps: 192-bit intermediate overflow that cancels back into 128-bit range! */
	alignas(16) uint8_t d1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t d2[DecimalSumStateOps::kStateSize]{};
	std::memset(d1, 0, sizeof(d1));
	std::memset(d2, 0, sizeof(d2));

	const NumericWideInt kNearMaxFinite128 =
		yaap::core::kDecimalInfinity - WideIntFromInt64(100);
	assert(yaap::core::DecimalFitsBank128(kNearMaxFinite128));

	DecimalAccum192 acc_pos{};
	acc_pos.AddWide(kNearMaxFinite128);
	acc_pos.AddWide(WideIntFromInt64(1000)); /* exceeds signed 128-bit finite bank max! */
	DecimalSumStateOps::AddAccum192(d1, acc_pos, 2);

	/* Before cancellation, finalizing d1 must report 128-bit overflow (false). */
	bool has_val = false;
	bool is_special = false;
	NumericWideInt out_dec = WideIntFromInt64(0);
	assert(!DecimalSumStateOps::TryFinalizeSum(d1, has_val, is_special, out_dec));

	/* Combine cancelling negative delta from d2 -> back inside 128-bit range! */
	DecimalSumStateOps::AddFinite(d2, WideIntFromInt64(-1500), 1);
	DecimalSumStateOps::Combine(d1, d2);
	assert(DecimalSumStateOps::TryFinalizeSum(d1, has_val, is_special, out_dec));
	assert(has_val && !is_special);
	assert(out_dec == kNearMaxFinite128 - WideIntFromInt64(500));
}

static void
TestExecutionSlotsSeparation()
{
	PipelineSharedControl ctl{};
	ctl.num_workers = 4;

	/* 1. Unbound worker fallback (leader vs bgworker). */
	ExecCtx leader_ctx{nullptr, nullptr, LEADER_WORKER_INDEX, &ctl};
	assert(ExecutionWorkerCount(leader_ctx) == 4u);
	assert(ExecutionWorkerSlot(leader_ctx) == 4u);
	assert(ExecutionTaskSlot(leader_ctx) == 4u);
	assert(ExecutionPartialSlot(leader_ctx) == 4u);

	ExecCtx worker_ctx{nullptr, nullptr, 2, &ctl};
	assert(ExecutionWorkerSlot(worker_ctx) == 2u);
	assert(ExecutionTaskSlot(worker_ctx) == 2u);
	assert(ExecutionPartialSlot(worker_ctx) == 2u);

	/* 2. Scheduled PIPELINE_RUN task with task_index=3 leasing MetaPipeline partial_slot_index=1:
	 *    task_index and partial_slot_index MUST remain distinct! */
	worker_ctx.task_index = 3u;
	worker_ctx.partial_slot_index = 1u;
	assert(ExecutionWorkerSlot(worker_ctx) == 2u);
	assert(ExecutionTaskSlot(worker_ctx) == 3u);
	assert(ExecutionPartialSlot(worker_ctx) == 1u);

	/* 3. Partitioned SINK_COMBINE / OPERATOR_WORK task (partial_slot_index = UINT32_MAX). */
	worker_ctx.task_index = 7u;
	worker_ctx.partial_slot_index = UINT32_MAX;
	assert(ExecutionTaskSlot(worker_ctx) == 7u);
	assert(ExecutionPartialSlot(worker_ctx) == 7u);
}

static void
TestPlanDescriptorInvariants()
{
	static_assert(alignof(CompiledPlanHeader) == 64);
	static_assert(std::is_trivially_copyable_v<OpDescriptor>);
	static_assert(std::is_trivially_copyable_v<PipelineSpec>);
	static_assert(std::is_trivially_copyable_v<MetaPipelineSpec>);
	static_assert(std::is_trivially_copyable_v<EventSpec>);
	static_assert(std::is_trivially_copyable_v<SharedChannelSpec>);
	assert(kCompiledPlanBinaryAbiTag != 0u);

	const uint16_t parts[] = {0u, 1u, 32767u, 65535u};
	const uint32_t blks[] = {0u, 1u, 0x7FFFFFFFu, 0xFFFFFFFEu};
	const uint16_t offs[] = {0u, 1u, 291u, 65535u};
	for (uint16_t p : parts)
	{
		for (uint32_t b : blks)
		{
			for (uint16_t o : offs)
			{
				const int64_t packed = PackHeapRowRef(p, b, o);
				uint16_t got_p = 0;
				uint32_t got_b = 0;
				uint16_t got_o = 0;
				UnpackHeapRowRef(packed, got_p, got_b, got_o);
				assert(got_p == p && got_b == b && got_o == o);
			}
		}
	}
}

static void
TestRequiredHeapBytesForRow()
{
	TupleDataLayoutSpec spec{};
	TupleDataLayoutInit(&spec);
	(void) TupleDataLayoutAppendColumn(&spec, TdcColumnKind::STRING_REF, 0, 0, 0);
	(void) TupleDataLayoutAppendColumn(&spec, TdcColumnKind::STRING_REF, 1, 0, 0);
	(void) TupleDataLayoutAppendColumn(&spec, TdcColumnKind::STRING_REF, 2, 0, 0);
	(void) TupleDataLayoutAppendAggregate(
		&spec, TdcAggKind::MIN_STRING, 3, 0,
		yaap::core::PhysicalType::STRING, yaap::core::PhysicalType::STRING);
	TupleDataLayoutSeal(&spec);
	TupleDataLayoutEnableValidity(&spec);

	const uint32_t layout_bytes = TupleDataLayoutSerializedBytes(spec);
	alignas(64) std::vector<uint8_t> layout_buf(layout_bytes, 0);
	TupleDataLayoutSerializeTo(spec, layout_buf.data(), layout_bytes);
	const auto *layout = reinterpret_cast<const TupleDataLayout *>(layout_buf.data());

	TupleDataCollection *tdc = nullptr;
	auto buf = AllocStandaloneTdc(layout, 4, 1024, tdc);
	uint8_t *row = nullptr;
	assert(TupleDataCollectionAppendRow(tdc, &row) == 0);
	std::memset(row, 0, layout->row_width);

	/* 1. 9..12B inline TdcStringRef + NULL column (with stale >12B bytes) + uninitialized MIN_STRING -> 0 heap bytes. */
	const TdcStringRef ref_11b = WriteStringIntoTdc(tdc, "11_byte_str");
	const TdcStringRef ref_stale = WriteStringIntoTdc(tdc, "stale_out_of_line_string_ignored_when_null");
	assert(ref_11b.len <= TdcStringRef::kInlineLength);
	assert(ref_stale.len > TdcStringRef::kInlineLength);
	std::memcpy(row + layout->columns[0].offset, &ref_11b, sizeof(ref_11b));
	std::memcpy(row + layout->columns[1].offset, &ref_stale, sizeof(ref_stale));
	SetColumnNullBit(layout, row, 1);
	SetColumnNullBit(layout, row, 2);
	const TdcStringRef uninit_agg = TdcStringRef::MakeUninitializedAgg();
	std::memcpy(row + layout->aggregates()[0].offset, &uninit_agg, sizeof(uninit_agg));
	assert(TupleDataCollectionRequiredHeapBytesForRow(layout, tdc, row) == 0u);

	/* 2. Out-of-line >12B column + inline <=12B MIN_STRING -> only column length counted. */
	const std::string kLongCol = "out_of_line_column_payload_29";
	const TdcStringRef ref_long_col = WriteStringIntoTdc(tdc, kLongCol);
	const TdcStringRef ref_inline_agg = WriteStringIntoTdc(tdc, "12_byte_aggr");
	assert(ref_long_col.len > TdcStringRef::kInlineLength &&
	       ref_inline_agg.len <= TdcStringRef::kInlineLength);
	uint8_t *bitmap = row + TupleDataLayoutValidityOffset(layout);
	bitmap[2 >> 3] &= static_cast<uint8_t>(~(1u << (2 & 7u)));
	std::memcpy(row + layout->columns[2].offset, &ref_long_col, sizeof(ref_long_col));
	std::memcpy(row + layout->aggregates()[0].offset, &ref_inline_agg, sizeof(ref_inline_agg));
	assert(TupleDataCollectionRequiredHeapBytesForRow(layout, tdc, row) == kLongCol.size());

	/* 3. Out-of-line >12B column + out-of-line >12B MIN_STRING -> both lengths counted. */
	const std::string kLongAgg = "out_of_line_min_string_agg_payload";
	const TdcStringRef ref_long_agg = WriteStringIntoTdc(tdc, kLongAgg);
	std::memcpy(row + layout->aggregates()[0].offset, &ref_long_agg, sizeof(ref_long_agg));
	assert(TupleDataCollectionRequiredHeapBytesForRow(layout, tdc, row) ==
	       kLongCol.size() + kLongAgg.size());
}

static void
TestErrorCaptureAndBridgeInvariants()
{
	/* P1 compile-time contract: DestroyRuntimeDsm must remain noexcept so
	 * C++ catch(...) blocks and MemoryContextResetCallback never siglongjmp. */
	static_assert(noexcept(pg_yaap::pipeline::DestroyRuntimeDsm(nullptr)),
	              "DestroyRuntimeDsm must be noexcept");

	MemoryContextData caller_mcxt{};
	TopMemoryContext = &g_fake_top_mcxt;
	ErrorContext = &g_fake_error_mcxt;

	/* P2: CaptureErrorDataInOwnContext() must restore CurrentMemoryContext
	 * on BOTH success and OOM failure paths. */
	CurrentMemoryContext = &caller_mcxt;
	g_stub_copy_error_oom = false;
	g_stub_copy_seen_mcxt = nullptr;
	g_stub_deleted_mcxt = nullptr;
	g_stub_last_sqlstate = ERRCODE_DIVISION_BY_ZERO;
	ErrorData *ed = yaap::postgres::CaptureErrorDataInOwnContext();
	assert(ed != nullptr);
	assert(ed->assoc_context == &g_fake_edata_mcxt);
	assert(g_stub_copy_seen_mcxt == &g_fake_edata_mcxt);
	assert(CurrentMemoryContext == &caller_mcxt);

	/* ReThrowTopMemoryErrorData reparents edata context under ErrorContext. */
	g_stub_reparented_mcxt = nullptr;
	g_stub_reparented_parent = nullptr;
	g_stub_rethrown_edata = nullptr;
	volatile bool caught_rethrow = false;
	PG_TRY();
	{
		yaap::postgres::ReThrowTopMemoryErrorData(ed);
	}
	PG_CATCH();
	{
		caught_rethrow = true;
	}
	PG_END_TRY();
	assert(caught_rethrow);
	assert(g_stub_reparented_mcxt == &g_fake_edata_mcxt);
	assert(g_stub_reparented_parent == ErrorContext);
	assert(g_stub_rethrown_edata == ed);
	assert(g_stub_last_sqlstate == ERRCODE_DIVISION_BY_ZERO);
	FreeErrorData(ed);

	/* OOM inside CaptureErrorDataInOwnContext() returns nullptr, deletes its
	 * child context, flushes error state, and restores caller context. */
	CurrentMemoryContext = &caller_mcxt;
	g_stub_copy_error_oom = true;
	g_stub_deleted_mcxt = nullptr;
	const int flushes_before = g_stub_flush_count;
	ErrorData *oom_ed = yaap::postgres::CaptureErrorDataInOwnContext();
	assert(oom_ed == nullptr);
	assert(g_stub_deleted_mcxt == &g_fake_edata_mcxt);
	assert(g_stub_flush_count == flushes_before + 1);
	assert(CurrentMemoryContext == &caller_mcxt);
	g_stub_copy_error_oom = false;

	/* P3b: ReThrowTopMemoryErrorData(nullptr) must default to
	 * ERRCODE_OUT_OF_MEMORY (never XX000), and preserve explicit SQLSTATE. */
	auto verify_null_rethrow_sqlstate = [](auto call_fn, int expected_sqlstate) {
		g_stub_last_sqlstate = 0;
		volatile bool caught = false;
		PG_TRY();
		{
			call_fn();
		}
		PG_CATCH();
		{
			caught = true;
		}
		PG_END_TRY();
		assert(caught);
		assert(g_stub_last_sqlstate == expected_sqlstate);
	};

	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr); },
		ERRCODE_OUT_OF_MEMORY);
	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr, 0); },
		ERRCODE_OUT_OF_MEMORY);
	verify_null_rethrow_sqlstate(
		[]() { yaap::postgres::ReThrowTopMemoryErrorData(nullptr, ERRCODE_QUERY_CANCELED); },
		ERRCODE_QUERY_CANCELED);

	CurrentMemoryContext = nullptr;
	ErrorContext = nullptr;
	TopMemoryContext = nullptr;
}

static void
TestDsaSafeAllocBounds()
{
	using namespace pg_yaap;
	auto check_safe = [](size_t req) {
		const size_t safe = YaapDsaSafeAllocBytes(req);
		assert(safe >= req);
		if (safe > 8192u && safe <= kYaapMaxSafeDsaOddSegmentBytes)
		{
			const size_t npages = (safe + kYaapPgFpmPageSize - 1u) / kYaapPgFpmPageSize;
			const size_t rem = (npages * sizeof(dsa_pointer)) % kYaapPgFpmPageSize;
			const size_t max_meta =
				(kYaapPgDsaHeaderReserve + npages * sizeof(dsa_pointer) + kYaapPgFpmPageSize - 1u) /
				kYaapPgFpmPageSize;
			assert(kYaapPgDsaHeaderReserve + rem + max_meta * sizeof(dsa_pointer) <= kYaapPgFpmPageSize);
		}
	};
	check_safe(4096u);
	check_safe(8192u);
	check_safe(16384u);
	check_safe(2ull * 1024ull * 1024ull - 4096u);
	check_safe(64ull * 1024ull * 1024ull + 12345u);
	check_safe(512ull * 1024ull * 1024ull);
	check_safe(512ull * 1024ull * 1024ull + 4096u);
	check_safe(700ull * 1024ull * 1024ull);

	/* Single allocation above 700 MiB (including values near SIZE_MAX that would
	 * wrap unsigned page-rounding arithmetic) returns InvalidDsaPointer with
	 * DSA_ALLOC_NO_OOM, and throws ERRCODE_PROGRAM_LIMIT_EXCEEDED otherwise. */
	const size_t oversized_reqs[] = {
		kYaapMaxSafeDsaOddSegmentBytes + 1u,
		kYaapMaxSafeDsaOddSegmentBytes + 4096u,
		std::numeric_limits<size_t>::max() - 4095u,
		std::numeric_limits<size_t>::max() - 100u,
		std::numeric_limits<size_t>::max(),
	};
	for (size_t req : oversized_reqs)
	{
		assert(YaapDsaSafeAllocBytes(req) == req);
		assert(!DsaPointerIsValid(YaapDsaAllocate(nullptr, req, DSA_ALLOC_NO_OOM)));
		bool rejected = false;
		try
		{
			(void) YaapDsaAllocate(nullptr, req);
		}
		catch (const yaap::postgres::YaapPgError &e)
		{
			rejected = (e.sqlstate() == ERRCODE_PROGRAM_LIMIT_EXCEEDED);
		}
		assert(rejected);
	}
}

static void
TestPgCppGuardHoldoffAndContextRestore()
{
	/* Simulate PostgreSQL errfinish() zeroing InterruptHoldoffCount /
	 * QueryCancelHoldoffCount and switching CurrentMemoryContext to ErrorContext
	 * before siglongjmp. Both InvokePgKernelCall and InvokePgCleanupNoThrow must
	 * restore all three so outer LWLock / HoldInterrupts scopes never underflow
	 * or remain stuck in ErrorContext. */
	MemoryContextData caller_mcxt{};
	MemoryContextData error_mcxt{};
	MemoryContext saved_mcxt = CurrentMemoryContext;
	MemoryContext saved_err_mcxt = ErrorContext;
	uint32 saved_holdoff = InterruptHoldoffCount;
	uint32 saved_cancel = QueryCancelHoldoffCount;

	CurrentMemoryContext = &caller_mcxt;
	ErrorContext = &error_mcxt;
	InterruptHoldoffCount = 2;
	QueryCancelHoldoffCount = 1;
	g_stub_last_sqlstate = ERRCODE_CONFIGURATION_LIMIT_EXCEEDED;

	/* 1. InvokePgKernelCall (void + value-returning) restores holdoff & context
	 *    before throwing so RAII LWLockRelease destructors see holdoff > 0. */
	bool saw_error_void = false;
	bool saw_holdoff_in_dtor = false;
	try
	{
		struct FakeLwLockGuard {
			bool *ok_out;
			~FakeLwLockGuard() noexcept
			{
				if (InterruptHoldoffCount == 2 && QueryCancelHoldoffCount == 1)
				{
					InterruptHoldoffCount = InterruptHoldoffCount - 1u;
					*ok_out = true;
				}
			}
		} guard{&saw_holdoff_in_dtor};
		yaap::postgres::InvokePgKernelCall([&]() {
			CurrentMemoryContext = ErrorContext;
			InterruptHoldoffCount = 0;
			QueryCancelHoldoffCount = 0;
			siglongjmp(*PG_exception_stack, 1);
		});
	}
	catch (const yaap::postgres::PgKernelErrorException &e)
	{
		saw_error_void = (e.sqlerrcode() == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
	}
	assert(saw_error_void);
	assert(saw_holdoff_in_dtor);
	assert(InterruptHoldoffCount == 1);
	assert(QueryCancelHoldoffCount == 1);
	assert(CurrentMemoryContext == &caller_mcxt);

	InterruptHoldoffCount = 3;
	QueryCancelHoldoffCount = 2;
	bool saw_error_ret = false;
	try
	{
		(void) yaap::postgres::InvokePgKernelCall([&]() -> int {
			CurrentMemoryContext = ErrorContext;
			InterruptHoldoffCount = 0;
			QueryCancelHoldoffCount = 0;
			siglongjmp(*PG_exception_stack, 1);
			return 0;
		});
	}
	catch (const yaap::postgres::PgKernelErrorException &e)
	{
		saw_error_ret = (e.sqlerrcode() == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
	}
	assert(saw_error_ret);
	assert(InterruptHoldoffCount == 3);
	assert(QueryCancelHoldoffCount == 2);
	assert(CurrentMemoryContext == &caller_mcxt);

	/* 2. InvokePgCleanupNoThrow swallows PG errors while restoring holdoff & context. */
	yaap::postgres::InvokePgCleanupNoThrow([&]() {
		CurrentMemoryContext = ErrorContext;
		InterruptHoldoffCount = 0;
		QueryCancelHoldoffCount = 0;
		siglongjmp(*PG_exception_stack, 1);
	});
	assert(InterruptHoldoffCount == 3);
	assert(QueryCancelHoldoffCount == 2);
	assert(CurrentMemoryContext == &caller_mcxt);

	CurrentMemoryContext = saved_mcxt;
	ErrorContext = saved_err_mcxt;
	InterruptHoldoffCount = saved_holdoff;
	QueryCancelHoldoffCount = saved_cancel;
}

}  // namespace

int
main()
{
	TestRowCopyPrimitives();
	TestRequiredHeapBytesForRow();
	TestAggStateKernels();
	TestExecutionSlotsSeparation();
	TestPlanDescriptorInvariants();
	TestErrorCaptureAndBridgeInvariants();
	TestDsaSafeAllocBounds();
	TestPgCppGuardHoldoffAndContextRestore();
	std::puts("executor_infra_unit: ALL TESTS PASSED");
	return 0;
}
