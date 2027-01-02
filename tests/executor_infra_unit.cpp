/*
 * tests/executor_infra_unit.cpp
 *
 * Pure C++20 PG-free unit tests (`-Dstandalone_no_pg=true`) for upper Executor
 * storage, memory, spill, and row-store infrastructure:
 *   1. row_store/row_copy.hpp & tuple_data_collection.hpp: CopyFixedRow,
 *      RelocateStringRefs, CopyGroupColumns, CopyAggregateState, and
 *      CopyRowWithHeap (inline <=12B strings, out-of-line >12B heap strings
 *      with heap offset relocation, validity bit preservation, and MIN_STRING /
 *      SUM_INT64 aggregate state preservation & heap relocation).
 *   2. functions/kernels/agg_state_kernels.hpp: CountStateOps, Int64SumStateOps,
 *      Int64MinMaxOps, and DecimalSumStateOps (including 192-bit intermediate
 *      overflow cancellation and 128-bit finalize overflow rejection).
 *   3. runtime/plan/compiled_plan_header.hpp & operator_descriptor.hpp:
 *      PackHeapRowRef / UnpackHeapRowRef round-trip and CompiledPlanHeader ABI.
 *   4. common/dsa_allocation.hpp: YaapDsaSafeAllocBytes pagemap safety bounds.
 *   5. common/exec_host_runtime.hpp + buffer_manager + row_store:
 *      Standalone memory arenas, YaapBufferSharedState, YaapSharedSegmentArena,
 *      YaapSegmentedTdc, YaapSpillStore temporary disk spill/reload, and
 *      AggregateHashTable (Swiss16 flat + segmented find/insert/probe/combine)
 *      compiled and linked with ZERO PostgreSQL headers or libraries.
 */

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "buffer_manager/yaap_shared_segment_arena.hpp"
#include "buffer_manager/yaap_spill_store.hpp"
#include "common/dsa_allocation.hpp"
#include "common/exec_error.hpp"
#include "common/exec_host_runtime.hpp"
#include "common/memory.hpp"
#include "common/pipeline_types.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "row_store/aggregate_hash_table.hpp"
#include "row_store/row_copy.hpp"
#include "row_store/tuple_data_collection.hpp"
#include "row_store/tuple_data_layout.hpp"
#include "row_store/tuple_data_ops.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/plan/operator_descriptor.hpp"

using namespace pg_yaap;
using namespace pg_yaap::pipeline;
using yaap::core::NumericWideInt;
using yaap::core::TdcStringRef;
using yaap::core::WideIntFromInt64;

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
	                        kInvalidShmemPtr, heap_capacity);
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
		assert(YaapAtomicRead(&dst_tdc->heap_used) == 37u);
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

	uint8_t *dst_row0 = nullptr;
	assert(TupleDataCollectionAppendRow(dst_tdc, &dst_row0) == 0);
	CopyRowWithHeap(layout, src_tdc, src_row0, dst_tdc, dst_row0);

	std::memset(TupleDataCollectionHeap(src_tdc), 'X', YaapAtomicRead(&src_tdc->heap_used));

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

	std::memset(TupleDataCollectionHeap(src_tdc), 'Y', YaapAtomicRead(&src_tdc->heap_used));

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

	alignas(8) uint8_t c1[CountStateOps::kStateSize]{};
	alignas(8) uint8_t c2[CountStateOps::kStateSize]{};
	CountStateOps::Init(c1);
	CountStateOps::Init(c2);
	CountStateOps::Add(c1, 150);
	CountStateOps::Add(c2, 275);
	CountStateOps::Combine(c1, c2);
	assert(CountStateOps::Finalize(c1) == 425);

	alignas(8) uint8_t s1[Int64SumStateOps::kStateSize]{};
	alignas(8) uint8_t s2[Int64SumStateOps::kStateSize]{};
	Int64SumStateOps::Init(s1);
	Int64SumStateOps::Init(s2);
	int64_t out_i64 = 123;
	assert(!Int64SumStateOps::Finalize(s1, out_i64));
	Int64SumStateOps::Add(s1, std::numeric_limits<int64_t>::max(), 1);
	Int64SumStateOps::Add(s1, 10, 1);
	Int64SumStateOps::Add(s2, -20, 1);
	Int64SumStateOps::Combine(s1, s2);
	assert(Int64SumStateOps::Finalize(s1, out_i64));
	assert(out_i64 == std::numeric_limits<int64_t>::max() - 10);

	alignas(8) uint8_t mm1[Int64MinMaxOps::kWithFlagStateSize]{};
	Int64MinMaxOps::InitWithFlag(mm1);
	assert(!Int64MinMaxOps::FinalizeWithFlag(mm1, out_i64));
	Int64MinMaxOps::UpdateWithFlag(mm1, 42, /*is_max=*/false);
	Int64MinMaxOps::UpdateWithFlag(mm1, -17, /*is_max=*/false);
	Int64MinMaxOps::UpdateWithFlag(mm1, 99, /*is_max=*/false);
	assert(Int64MinMaxOps::FinalizeWithFlag(mm1, out_i64) && out_i64 == -17);

	alignas(16) uint8_t d1[DecimalSumStateOps::kStateSize]{};
	alignas(16) uint8_t d2[DecimalSumStateOps::kStateSize]{};
	std::memset(d1, 0, sizeof(d1));
	std::memset(d2, 0, sizeof(d2));

	const NumericWideInt kNearMaxFinite128 =
		yaap::core::kDecimalInfinity - WideIntFromInt64(100);
	assert(yaap::core::DecimalFitsBank128(kNearMaxFinite128));

	DecimalAccum192 acc_pos{};
	acc_pos.AddWide(kNearMaxFinite128);
	acc_pos.AddWide(WideIntFromInt64(1000));
	DecimalSumStateOps::AddAccum192(d1, acc_pos, 2);

	bool has_val = false;
	bool is_special = false;
	NumericWideInt out_dec = WideIntFromInt64(0);
	assert(!DecimalSumStateOps::TryFinalizeSum(d1, has_val, is_special, out_dec));

	DecimalSumStateOps::AddFinite(d2, WideIntFromInt64(-1500), 1);
	DecimalSumStateOps::Combine(d1, d2);
	assert(DecimalSumStateOps::TryFinalizeSum(d1, has_val, is_special, out_dec));
	assert(has_val && !is_special);
	assert(out_dec == kNearMaxFinite128 - WideIntFromInt64(500));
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

	const std::string kLongAgg = "out_of_line_min_string_agg_payload";
	const TdcStringRef ref_long_agg = WriteStringIntoTdc(tdc, kLongAgg);
	std::memcpy(row + layout->aggregates()[0].offset, &ref_long_agg, sizeof(ref_long_agg));
	assert(TupleDataCollectionRequiredHeapBytesForRow(layout, tdc, row) ==
	       kLongCol.size() + kLongAgg.size());
}

static void
TestDsaSafeAllocBounds()
{
	auto check_safe = [](size_t req) {
		const size_t safe = YaapDsaSafeAllocBytes(req);
		assert(safe >= req);
		if (safe > 8192u && safe <= kYaapMaxSafeDsaOddSegmentBytes)
		{
			const size_t npages = (safe + kYaapShmemPageBytes - 1u) / kYaapShmemPageBytes;
			const size_t rem = (npages * sizeof(YaapShmemPtr)) % kYaapShmemPageBytes;
			const size_t max_meta =
				(kYaapShmemSegmentHeaderReserveBytes + npages * sizeof(YaapShmemPtr) +
				 kYaapShmemPageBytes - 1u) /
				kYaapShmemPageBytes;
			assert(kYaapShmemSegmentHeaderReserveBytes + rem + max_meta * sizeof(YaapShmemPtr) <=
			       kYaapShmemPageBytes);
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
		assert(!ShmemPtrIsValid(YaapDsaAllocate(nullptr, req, kShmemAllocNoOom)));
		bool rejected = false;
		try
		{
			(void) YaapDsaAllocate(nullptr, req);
		}
		catch (const YaapExecError &e)
		{
			rejected = (e.sqlstate() == YaapSqlState::kProgramLimitExceeded);
		}
		assert(rejected);
	}
}

static void
TestStandaloneBufferSpillAndAggregateHashTable()
{
	/* Exercise standalone memory contexts, standalone shared-memory area,
	 * YaapBufferSharedState, YaapSharedSegmentArena, YaapSegmentedTdc,
	 * YaapSpillStore (both shared fileset and local temp spill), and Swiss16
	 * AggregateHashTable completely without PostgreSQL! */
	ScopedHostMemoryContext root_ctx =
		ScopedHostMemoryContext::Create(nullptr, "standalone_executor_test");
	ScopedHostMemoryContextSwitch ctx_switch(root_ctx.get());

	YaapShmemArea *shmem = CreateStandaloneTestShmemArea(32ull * 1024ull * 1024ull);
	assert(shmem != nullptr);

	char tmp_dir_tmpl[] = "/tmp/yaap_standalone_spill_XXXXXX";
	char *tmp_dir = ::mkdtemp(tmp_dir_tmpl);
	assert(tmp_dir != nullptr);
	YaapSpillFileSet *spill_fs = CreateStandaloneTestSpillFileSet(tmp_dir);
	assert(spill_fs != nullptr);

	buffer::YaapBufferSharedState budget{};
	buffer::YaapBufferSharedStateInit(&budget, 16ull * 1024ull * 1024ull, 8ull * 1024ull * 1024ull);

	const YaapShmemPtr arena_dp = buffer::YaapSharedSegmentArenaCreate(
		shmem, &budget, 7, 64u * 1024u);
	assert(ShmemPtrIsValid(arena_dp));

	/* Build a (INT32 key, STRING_REF str, SUM_INT64 sum) layout in shmem. */
	TupleDataLayoutSpec spec{};
	TupleDataLayoutInit(&spec);
	(void) TupleDataLayoutAppendColumn(&spec, TdcColumnKind::INT32, 0, 0);
	(void) TupleDataLayoutAppendColumn(&spec, TdcColumnKind::STRING_REF, 1, 0);
	(void) TupleDataLayoutAppendAggregate(&spec, TdcAggKind::SUM_INT64, 2, 0);
	TupleDataLayoutEnableValidity(&spec);
	TupleDataLayoutSeal(&spec);
	const uint32_t lbytes = TupleDataLayoutSerializedBytes(spec);
	const YaapShmemPtr layout_dp = YaapDsaAllocateZero(shmem, lbytes);
	auto *layout = static_cast<TupleDataLayout *>(YaapShmemGetAddress(shmem, layout_dp));
	TupleDataLayoutSerializeTo(spec, layout, lbytes);

	/* 1. Segmented TDC append + shared spill/reload round-trip. */
	buffer::YaapSegmentedTdc seg_tdc{};
	buffer::YaapSegmentedTdcInit(&seg_tdc, arena_dp, layout_dp, 0, layout->row_width, 4, 256);
	for (int32_t i = 0; i < 15; ++i)
	{
		buffer::YaapSegmentedRowHandle rh{};
		TupleDataCollection *store = nullptr;
		uint8_t *row = nullptr;
		assert(buffer::YaapSegmentedTdcAppendWithHeap(shmem, &budget, &seg_tdc, 32, &rh, &store, &row));
		std::memset(row, 0, layout->row_width);
		std::memcpy(row + layout->columns[0].offset, &i, sizeof(i));
		const std::string payload = "standalone_spill_payload_row_" + std::to_string(i);
		const TdcStringRef sref = WriteStringIntoTdc(store, payload);
		std::memcpy(row + layout->columns[1].offset, &sref, sizeof(sref));
	}
	assert(seg_tdc.segment_count >= 3u);
	buffer::YaapSegmentedTdcSealPublish(shmem, &seg_tdc);

	buffer::YaapSpillStore shared_spill(root_ctx.get());
	shared_spill.AttachSharedFileSet(spill_fs);
	buffer::YaapSpillExtent seg_extent{};
	assert(buffer::YaapSharedSegmentSpill(shmem, &budget, seg_tdc.first, arena_dp, &shared_spill, &seg_extent));
	assert(shared_spill.PrefetchBlock(seg_extent));
	assert(buffer::YaapSharedSegmentReload(shmem, &budget, seg_tdc.first, arena_dp, &shared_spill, seg_extent));
	shared_spill.Close();
	shared_spill.DeleteSharedFile(seg_extent.file_name);

	/* Also verify local spill store + YaapSegmentedTdcSpill/Reload. */
	auto *first_seg = buffer::YaapSharedSegmentResolve(shmem, arena_dp, seg_tdc.first);
	auto *first_store = static_cast<TupleDataCollection *>(YaapShmemGetAddress(shmem, first_seg->payload_dp));
	buffer::YaapSpillStore local_spill(root_ctx.get());
	buffer::YaapSpillExtent local_ext{};
	assert(buffer::YaapSegmentedTdcSpill(first_store, &local_spill, &local_ext));
	TupleDataCollection *reloaded_tdc = buffer::YaapSegmentedTdcReload(
		local_ext, &local_spill, root_ctx.get(), layout_dp);
	assert(reloaded_tdc != nullptr);
	assert(YaapAtomicRead(&reloaded_tdc->row_count) == YaapAtomicRead(&first_store->row_count));

	const YaapShmemPtr pub_dp = buffer::YaapSegmentedTdcPublishDesc(shmem, seg_tdc);
	const auto *pub_desc = buffer::YaapSegmentedTdcResolveDesc(shmem, pub_dp);
	buffer::YaapSegmentedTdcReader reader{};
	buffer::YaapSegmentedTdcReaderInitShared(&reader, shmem, pub_desc);
	int32_t expected_idx = 0;
	for (;;)
	{
		buffer::YaapSegmentedRowHandle rh{};
		TupleDataCollection *st = nullptr;
		const uint8_t *row = nullptr;
		if (!buffer::YaapSegmentedTdcReaderNext(shmem, &reader, &rh, &st, &row))
			break;
		int32_t k = -1;
		TdcStringRef sr{};
		std::memcpy(&k, row + layout->columns[0].offset, sizeof(k));
		std::memcpy(&sr, row + layout->columns[1].offset, sizeof(sr));
		assert(k == expected_idx);
		assert(ReadStringFromTdc(st, sr) == "standalone_spill_payload_row_" + std::to_string(expected_idx));
		++expected_idx;
	}
	assert(expected_idx == 15);
	buffer::YaapSegmentedTdcReaderClose(shmem, &reader);
	buffer::YaapSegmentedTdcDestroy(shmem, &budget, &seg_tdc);
	YaapShmemFree(shmem, pub_dp);

	/* 2. Swiss16 AggregateHashTable standalone batch insert + probe + combine. */
	const uint32_t aht_cap = AggregateHashTableChooseCapacity(64);
	const YaapShmemPtr tdc_dp = TupleDataCollectionAllocate(shmem, 64, layout->row_width, 4096);
	auto *aht_tdc = static_cast<TupleDataCollection *>(YaapShmemGetAddress(shmem, tdc_dp));
	TupleDataCollectionInit(aht_tdc, 64, layout->row_width, layout_dp, 4096);

	const YaapShmemPtr aht_dp = YaapDsaAllocateZero(shmem, AggregateHashTableAllocSize(aht_cap));
	auto *aht = static_cast<AggregateHashTable *>(YaapShmemGetAddress(shmem, aht_dp));
	AggregateHashTableInit(aht, aht_cap, tdc_dp);

	PipelineChunk chunk{};
	chunk.reset();
	chunk.count = 8;
	for (uint16_t r = 0; r < 8; ++r)
	{
		const int32_t g = static_cast<int32_t>(r % 4);
		chunk.int32_col(0)[r] = g;
		chunk.set_valid(0, r);
		const std::string gs = "group_str_payload_" + std::to_string(g);
		chunk.string_col(1)[r] = chunk.store_column_string_bytes(1, gs.data(), static_cast<uint32_t>(gs.size()));
		chunk.set_valid(1, r);
		chunk.int64_col(2)[r] = 10;
		chunk.set_valid(2, r);
	}

	uint64_t hashes[8]{};
	HashGroupBatchLogical(layout, chunk, hashes);
	AggregateHashTableBatchProbeInput probe_in[8]{};
	AggregateHashTableBatchProbeResult probe_out[8]{};
	for (uint16_t r = 0; r < 8; ++r)
		probe_in[r] = AggregateHashTableBatchProbeInput{r, hashes[r]};

	AggregateHashTableFindOrInsertBatch(aht, aht_tdc, layout, chunk, probe_in, 8, probe_out);
	assert(YaapAtomicRead(&aht_tdc->row_count) == 4u);
	for (uint16_t r = 0; r < 8; ++r)
	{
		uint8_t *row_ptr = TupleDataCollectionGetRow(aht_tdc, probe_out[r].canonical_row_idx);
		UpdateAggregates(layout, row_ptr, chunk, r, aht_tdc, shmem, &budget);
	}

	const uint16_t hits = AggregateHashTableProbeOnlyBatch(
		aht, aht_tdc, layout, chunk, probe_in, 8, probe_out);
	assert(hits == 8u);

	for (uint32_t g = 0; g < 4u; ++g)
	{
		int64_t sum = 0;
		const uint8_t *rp = TupleDataCollectionGetRowConst(aht_tdc, g);
		assert(yaap::core::agg_kernels::Int64SumStateOps::Finalize(
			rp + layout->aggregates()[0].offset, sum));
		assert(sum == 20);
	}

	YaapShmemFree(shmem, aht_dp);
	YaapShmemFree(shmem, tdc_dp);
	YaapShmemFree(shmem, layout_dp);
	buffer::YaapSharedSegmentArenaDestroy(shmem, &budget, arena_dp);
	assert(buffer::YaapBufferResidentBytes(&budget) == 0);

	DestroyStandaloneTestSpillFileSet(spill_fs);
	std::error_code ec;
	std::filesystem::remove_all(tmp_dir, ec);
	DestroyStandaloneTestShmemArea(shmem);
}

static void
TestStandaloneMemoryContextHierarchyAndFifoFree()
{
	const auto &ops = GetExecHostRuntimeOps();
	ScopedHostMemoryContext parent =
		ScopedHostMemoryContext::Create(nullptr, "parent_ctx");
	assert(parent.get() != nullptr);

	/* FIFO & interleaved free exercising O(1) swap-with-tail slot updates. */
	std::vector<void *> ptrs;
	for (size_t i = 0; i < 64; ++i)
	{
		void *p = YaapMcxtAllocZero(parent.get(), 32 + i * 8);
		assert(p != nullptr);
		std::memset(p, static_cast<int>(i & 0x7F), 32 + i * 8);
		ptrs.push_back(p);
	}
	for (size_t i = 0; i < 64; i += 2)
		YaapMcxtFree(ptrs[i]);
	for (size_t i = 1; i < 64; i += 2)
		YaapMcxtFree(ptrs[i]);

	/* Raw child + grandchild contexts switched active must cascade-clean and
	 * restore current_memory_context when the ancestor parent is deleted. */
	const YaapMemoryContext prev_cur = YaapCurrentMemoryContext();
	YaapMemoryContext child = ops.mcxt_create_child(
		parent.get(), "raw_child", 0, 1024, 8192);
	YaapMemoryContext grandchild = ops.mcxt_create_child(
		child, "raw_grandchild", 0, 1024, 8192);
	assert(child != nullptr && grandchild != nullptr);
	(void) YaapMcxtAlloc(child, 256);
	(void) YaapMcxtAlloc(grandchild, 512);
	(void) YaapSwitchMemoryContext(grandchild);
	assert(YaapCurrentMemoryContext() == grandchild);

	parent.Reset(prev_cur);
	assert(YaapCurrentMemoryContext() == prev_cur);
}

static void
TestBoundedSpinLock()
{
	/* 1. Multi-threaded mutual exclusion under contention. */
	{
		YaapSpinLock lock{};
		YaapSpinLockInit(&lock);
		constexpr int kThreads = 4;
		constexpr int kItersPerThread = 20000;
		int64_t shared_counter = 0;

		std::vector<std::thread> threads;
		threads.reserve(kThreads);
		for (int t = 0; t < kThreads; ++t)
		{
			threads.emplace_back([&]() {
				for (int i = 0; i < kItersPerThread; ++i)
				{
					YaapSpinLockAcquire(&lock);
					++shared_counter;
					YaapSpinLockRelease(&lock);
				}
			});
		}
		for (auto &th : threads)
			th.join();
		assert(shared_counter == static_cast<int64_t>(kThreads) * kItersPerThread);
	}

	/* 2. Bounded non-throwing acquire times out cleanly when held, and succeeds
	 *    once a peer releases the lock. */
	{
		YaapSpinLock lock{};
		YaapSpinLockInit(&lock);
		YaapSpinLockAcquire(&lock);

		const auto t0 = std::chrono::steady_clock::now();
		assert(!YaapSpinLockTryAcquireBounded(&lock, 20000u));
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - t0).count();
		assert(elapsed_ms >= 15 && elapsed_ms < 2000);

		std::thread releaser([&]() {
			YaapSleepMicros(10000);
			YaapSpinLockRelease(&lock);
		});
		assert(YaapSpinLockTryAcquireBounded(&lock, 2000000u));
		YaapSpinLockRelease(&lock);
		releaser.join();
	}

	/* 3. Stuck spinlock raises YaapExecError(kInternalError) after timeout. */
	{
		YaapSpinLock lock{};
		YaapSpinLockInit(&lock);
		YaapSpinLockAcquire(&lock);

		bool caught_stuck = false;
		const auto t0 = std::chrono::steady_clock::now();
		try
		{
			YaapSpinLockAcquireWithTimeout(&lock, 20000u);
		}
		catch (const YaapExecError &e)
		{
			caught_stuck = (e.sqlstate() == YaapSqlState::kInternalError) &&
			               (std::strstr(e.what(), "stuck spinlock") != nullptr);
		}
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - t0).count();
		YaapSpinLockRelease(&lock);
		assert(caught_stuck);
		assert(elapsed_ms >= 15 && elapsed_ms < 2000);
	}

	/* 4. Pending interrupt / cancel breaks out of YaapSpinLockAcquire promptly
	 *    even with the default 60-second stuck-lock timeout. */
	{
		static std::atomic<bool> s_cancel_flag{false};
		s_cancel_flag.store(false, std::memory_order_relaxed);

		struct RestoreOpsGuard {
			ExecHostRuntimeOps saved;
			~RestoreOpsGuard() noexcept { RegisterExecHostRuntimeOps(saved); }
		} restore_guard{GetExecHostRuntimeOps()};

		ExecHostRuntimeOps custom_ops = restore_guard.saved;
		custom_ops.is_interrupt_pending = []() noexcept -> bool {
			return s_cancel_flag.load(std::memory_order_acquire);
		};
		custom_ops.check_for_interrupts = []() {
			if (s_cancel_flag.load(std::memory_order_acquire))
				YaapThrowError(YaapSqlState::kQueryCanceled, "canceling statement due to user request");
		};
		RegisterExecHostRuntimeOps(custom_ops);

		YaapSpinLock lock{};
		YaapSpinLockInit(&lock);
		YaapSpinLockAcquire(&lock);

		std::thread canceler([&]() {
			YaapSleepMicros(15000);
			s_cancel_flag.store(true, std::memory_order_release);
		});

		bool caught_cancel = false;
		const auto t0 = std::chrono::steady_clock::now();
		try
		{
			YaapSpinLockAcquire(&lock);
		}
		catch (const YaapExecError &e)
		{
			caught_cancel = (e.sqlstate() == YaapSqlState::kQueryCanceled);
		}
		const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
			std::chrono::steady_clock::now() - t0).count();
		canceler.join();
		YaapSpinLockRelease(&lock);
		assert(caught_cancel);
		assert(elapsed_ms < 2000);
	}
}

void
TestZeroWidthTupleDataCollection()
{
	/* Regression for #365: 0-key / 0-payload hash joins legitimately build a
	 * TupleDataCollection with row_width == 0.  Allocation must be at least
	 * sizeof(TupleDataCollection) and Init/AppendRow/GetRow must succeed
	 * without tripping debug assertions. */
	const uint32_t cap = TupleDataCollectionClampRowCapacity(1024u, 0u, 0u, 1u);
	assert(cap == 1024u);
	const size_t alloc_bytes = TupleDataCollectionAllocSize(cap, 0u, 0u);
	assert(alloc_bytes >= sizeof(TupleDataCollection));
	std::vector<uint8_t> storage(alloc_bytes, 0xCCu);
	auto *tdc = reinterpret_cast<TupleDataCollection *>(storage.data());
	TupleDataCollectionInit(tdc, cap, 0u, kInvalidShmemPtr, 0u);
	assert(tdc->row_width == 0u);
	assert(tdc->row_capacity == cap);
	assert(YaapAtomicRead(&tdc->row_count) == 0u);
	uint8_t *row0 = nullptr;
	uint8_t *row1 = nullptr;
	assert(TupleDataCollectionAppendRow(tdc, &row0) == 0u);
	assert(TupleDataCollectionAppendRow(tdc, &row1) == 1u);
	assert(row0 == &tdc->rows[0]);
	assert(row1 == &tdc->rows[0]);
	assert(TupleDataCollectionGetRowConst(tdc, 1u) == &tdc->rows[0]);
	assert(YaapAtomicRead(&tdc->row_count) == 2u);
}

}  // namespace

int
main()
{
	TestRowCopyPrimitives();
	TestRequiredHeapBytesForRow();
	TestAggStateKernels();
	TestPlanDescriptorInvariants();
	TestDsaSafeAllocBounds();
	TestStandaloneBufferSpillAndAggregateHashTable();
	TestStandaloneMemoryContextHierarchyAndFifoFree();
	TestBoundedSpinLock();
	TestZeroWidthTupleDataCollection();
	std::puts("executor_infra_unit: ALL TESTS PASSED");
	return 0;
}
