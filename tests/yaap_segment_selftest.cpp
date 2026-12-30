extern "C" {
#include "postgres.h"
#include "fmgr.h"
#include "storage/lwlock.h"
#include "utils/dsa.h"
}

#include <cstdio>
#include <cstring>

#include "common/dsa_allocation.hpp"
#include "common/pg_interrupts.hpp"
#include "postgres/compat/pg_cpp_guard.hpp"
#include "common/trace_probe.hpp"
#include "buffer_manager/yaap_buffer_shared.hpp"
#include "buffer_manager/yaap_segment_lifecycle.hpp"
#include "row_store/yaap_segmented_tdc.hpp"
#include "operators/join/exec_hash_join_probe.hpp"
#include "operators/sort_window/window_unordered_key_counter.hpp"

extern "C" {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#endif
PG_MODULE_MAGIC;
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
}

namespace pg_yaap::pipeline {

YaapTraceLocalState *g_yaap_trace_local = nullptr;
YaapTraceLocalState *g_yaap_trace_detail_local = nullptr;

void
YaapTraceRecordInstantImpl(YaapTraceEventType,
                           YaapTraceCategory,
                           uint32_t,
                           uint32_t,
                           uint64_t) noexcept
{
}

void
YaapTraceRecordDurationImpl(YaapTraceEventType,
                            YaapTraceCategory,
                            uint32_t,
                            uint32_t,
                            const YaapTraceTimePoint &,
                            const YaapTraceTimePoint &,
                            uint64_t,
                            YaapTraceWaitKind) noexcept
{
}

}  // namespace pg_yaap::pipeline

/* Regression: unrelated resident data above 75% must not empty all probe
 * tails. Quota exhaustion and actual allocation pressure must still flush. */
static_assert(!pg_yaap::pipeline::HashJoinProbeShouldSpillTail(3, 8, 800, 1000, 20));
static_assert(!pg_yaap::pipeline::HashJoinProbeShouldSpillTail(3, 8, 980, 1000, 20));
static_assert(pg_yaap::pipeline::HashJoinProbeShouldSpillTail(3, 8, 981, 1000, 20));
static_assert(pg_yaap::pipeline::HashJoinProbeShouldSpillTail(8, 8, 100, 1000, 20));
static_assert(!pg_yaap::pipeline::HashJoinProbeShouldSpillTail(0, 8, 1000, 1000, 2000));
static_assert(pg_yaap::pipeline::HashJoinProbeShouldSpillTail(1, 8, 0, 1000, 2000));

/* Regression: PG dsa.c::make_new_segment() odd-sized segment pagemap overflow
 * guard must leave <=1 MiB segment sizes unchanged, round unsafe page counts up
 * to a 2 MiB boundary, and preserve >512 MiB requests for NO_OOM checks. */
static_assert(pg_yaap::YaapDsaSafeAllocBytes(256u * 1024u) == 256u * 1024u);
static_assert(pg_yaap::YaapDsaSafeAllocBytes(1024u * 1024u) == 1024u * 1024u);
static_assert(pg_yaap::YaapDsaSafeAllocBytes(368u * 4096u) == 512u * 4096u);
static_assert(pg_yaap::YaapDsaSafeAllocBytes(512ull * 1024ull * 1024ull) == 512ull * 1024ull * 1024ull);

extern "C" {
PGDLLEXPORT Datum pg_yaap_segment_selftest(PG_FUNCTION_ARGS);
PG_FUNCTION_INFO_V1(pg_yaap_segment_selftest);
}

namespace {

int
GetSelftestDsaTrancheId()
{
	static int selftest_dsa_tranche_id = 0;
	if (selftest_dsa_tranche_id == 0)
	{
		selftest_dsa_tranche_id = LWLockNewTrancheId();
		LWLockRegisterTranche(selftest_dsa_tranche_id, "pg_yaap_segment_selftest");
	}
	return selftest_dsa_tranche_id;
}

bool
RunSegmentSelftestBody(MemoryContext context, dsa_area *dsa,
                       char *errbuf, size_t errbuf_size)
{
	auto fail = [&](const char *msg) -> bool {
		std::snprintf(errbuf, errbuf_size, "%s", msg);
		return false;
	};

	auto *buffer_state = static_cast<pg_yaap::buffer::YaapBufferSharedState *>(
		MemoryContextAllocZero(context, sizeof(pg_yaap::buffer::YaapBufferSharedState)));
	pg_yaap::buffer::YaapBufferSharedStateInit(buffer_state,
		64u * 1024u * 1024u, 48u * 1024u * 1024u);
	dsa_set_size_limit(dsa, 64u * 1024u * 1024u);

	/* Exercise the >1GiB flag without reserving/touching a huge mapping:
	 * the 64MiB area cap must reject it via NO_OOM, not size-check ERROR. */
	const size_t huge_bytes = static_cast<size_t>(MaxAllocSize) + 1u;
	if (DsaPointerIsValid(pg_yaap::YaapDsaAllocate(dsa, huge_bytes, DSA_ALLOC_NO_OOM)) ||
		DsaPointerIsValid(pg_yaap::YaapDsaAllocate(dsa, huge_bytes, DSA_ALLOC_NO_OOM | DSA_ALLOC_ZERO)))
		return fail("pg_yaap: huge DSA allocation bypassed area capacity");

	dsa_pointer arena_dp = pg_yaap::buffer::YaapSharedSegmentArenaCreate(
		dsa, buffer_state, 99, 256u * 1024u);
	pg_yaap::buffer::YaapSegmentedTdc tdc;
	pg_yaap::buffer::YaapSegmentedTdcInit(&tdc, arena_dp, InvalidDsaPointer,
		0, 8, 2, 0);
	for (uint32_t i = 0; i < 5; ++i)
	{
		pg_yaap::buffer::YaapSegmentedRowHandle handle;
		pg_yaap::pipeline::TupleDataCollection *store = nullptr;
		uint8_t *row = nullptr;
		if (!pg_yaap::buffer::YaapSegmentedTdcAppend(dsa, buffer_state, &tdc,
			&handle, &store, &row))
			return fail("pg_yaap segment self-test append failed");
		std::memcpy(row, &i, sizeof(i));
	}
	pg_yaap::buffer::YaapSegmentedTdcSealPublish(dsa, &tdc);
	dsa_pointer shared_desc_dp = pg_yaap::buffer::YaapSegmentedTdcPublishDesc(dsa, tdc);
	const auto *shared_desc = pg_yaap::buffer::YaapSegmentedTdcResolveDesc(dsa, shared_desc_dp);
	if (shared_desc == nullptr)
		return fail("pg_yaap segment self-test shared descriptor missing");

	pg_yaap::buffer::YaapSegmentedTdcReader reader;
	pg_yaap::buffer::YaapSegmentedTdcReaderInitShared(&reader, dsa, shared_desc);
	uint32_t seen = 0;
	for (;;)
	{
		pg_yaap::buffer::YaapSegmentedRowHandle handle;
		pg_yaap::pipeline::TupleDataCollection *store = nullptr;
		const uint8_t *row = nullptr;
		if (!pg_yaap::buffer::YaapSegmentedTdcReaderNext(dsa, &reader,
			&handle, &store, &row))
			break;
		if (row == nullptr || store == nullptr)
		{
			pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &reader);
			return fail("pg_yaap segment self-test row resolve failed");
		}
		++seen;
	}
	pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &reader);
	if (seen != 5 || tdc.segment_count != 3)
	{
		std::snprintf(errbuf, errbuf_size,
			"pg_yaap segment self-test saw %u rows across %u segments",
			seen, tdc.segment_count);
		return false;
	}

	/* A materialized input must be replayable by independent consumers. */
	pg_yaap::buffer::YaapSegmentedTdcReader first_reader, second_reader;
	pg_yaap::buffer::YaapSegmentedTdcReaderInitShared(&first_reader, dsa, shared_desc);
	pg_yaap::buffer::YaapSegmentedTdcReaderInitShared(&second_reader, dsa, shared_desc);
	for (uint32_t i = 0; i < 5; ++i)
	{
		for (auto *cursor : {&first_reader, &second_reader})
		{
			pg_yaap::buffer::YaapSegmentedRowHandle handle;
			pg_yaap::pipeline::TupleDataCollection *store = nullptr;
			const uint8_t *row = nullptr;
			uint32_t value = UINT32_MAX;
			if (!pg_yaap::buffer::YaapSegmentedTdcReaderNext(dsa, cursor, &handle, &store, &row) || !row)
			{
				pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &first_reader);
				pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &second_reader);
				return fail("pg_yaap segment self-test replay failed");
			}
			std::memcpy(&value, row, sizeof(value));
			if (value != i)
			{
				pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &first_reader);
				pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &second_reader);
				return fail("pg_yaap segment self-test replay mismatch");
			}
		}
	}
	pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &first_reader);
	pg_yaap::buffer::YaapSegmentedTdcReaderClose(dsa, &second_reader);

	auto *first_segment = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp, tdc.first);
	auto *first_store = first_segment != nullptr
		? static_cast<pg_yaap::pipeline::TupleDataCollection *>(
			dsa_get_address(dsa, first_segment->payload_dp)) : nullptr;
	if (first_store == nullptr)
		return fail("pg_yaap segment self-test first store missing");

	pg_yaap::buffer::YaapSpillStore spill(context);
	pg_yaap::buffer::YaapSpillExtent extent{};
	if (!pg_yaap::buffer::YaapSegmentedTdcSpill(first_store, &spill, &extent))
		return fail("pg_yaap segment self-test spill failed");
	auto *reloaded = pg_yaap::buffer::YaapSegmentedTdcReload(extent, &spill,
		context, InvalidDsaPointer);
	if (reloaded == nullptr || pg_atomic_read_u32(&reloaded->row_count) !=
		pg_atomic_read_u32(&first_store->row_count))
		return fail("pg_yaap segment self-test reload row count mismatch");

	pg_yaap::buffer::YaapSpillExtent segment_extent{};
	if (!pg_yaap::buffer::YaapSharedSegmentSpill(dsa, buffer_state, tdc.first,
		arena_dp, &spill, &segment_extent))
		return fail("pg_yaap segment self-test shared spill failed");
	if (!pg_yaap::buffer::YaapSharedSegmentReload(dsa, buffer_state, tdc.first,
		arena_dp, &spill, segment_extent))
		return fail("pg_yaap segment self-test shared reload failed");
	auto *reloaded_segment = pg_yaap::buffer::YaapSharedSegmentResolve(dsa,
		arena_dp, tdc.first);
	if (reloaded_segment == nullptr || pg_atomic_read_u32(&reloaded_segment->state) !=
		static_cast<uint32_t>(pg_yaap::buffer::YaapSharedSegmentState::PUBLISHED))
		return fail("pg_yaap segment self-test shared reload state mismatch");

	/* A live reader prevents spill/retirement; reload retains immutable state. */
	pg_yaap::buffer::YaapSharedSegmentReadLease lease;
	if (!pg_yaap::buffer::YaapSharedSegmentAcquireRead(dsa, arena_dp, tdc.first, &lease) ||
		pg_yaap::buffer::YaapSharedSegmentRetire(dsa, buffer_state, arena_dp, tdc.first) ||
		pg_yaap::buffer::YaapSharedSegmentSpill(dsa, buffer_state, tdc.first,
			arena_dp, &spill, &segment_extent))
	{
		pg_yaap::buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);
		return fail("pg_yaap segment self-test live lease protection failed");
	}
	pg_yaap::buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &lease);

	const auto old_handle = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
		dsa, buffer_state, arena_dp, 0, 0);
	auto *reusable = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp, old_handle);
	pg_yaap::buffer::YaapSharedSegmentSeal(reusable);
	pg_yaap::buffer::YaapSharedSegmentPublish(reusable);
	if (!pg_yaap::buffer::YaapSharedSegmentRetire(dsa, buffer_state, arena_dp, old_handle))
		return fail("pg_yaap segment self-test retirement failed");

	const auto new_handle = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
		dsa, buffer_state, arena_dp, 0, 0);
	if (new_handle.segment_id != old_handle.segment_id ||
		new_handle.generation == old_handle.generation ||
		pg_yaap::buffer::YaapSharedSegmentAcquireRead(dsa, arena_dp, old_handle, &lease))
		return fail("pg_yaap segment self-test stale generation accepted");

	reusable = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp, new_handle);
	pg_yaap::buffer::YaapSharedSegmentSeal(reusable);
	pg_yaap::buffer::YaapSharedSegmentPublish(reusable);
	if (!pg_yaap::buffer::YaapSharedSegmentRetire(dsa, buffer_state, arena_dp, new_handle))
		return fail("pg_yaap segment self-test reused retirement failed");

	const auto discard_handle = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
		dsa, buffer_state, arena_dp, 0, 0);
	auto *discard = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp, discard_handle);
	pg_yaap::buffer::YaapSharedSegmentSeal(discard);
	pg_yaap::buffer::YaapSharedSegmentPublish(discard);
	const uint64_t before_discard = pg_yaap::buffer::YaapBufferResidentBytes(buffer_state);
	const uint64_t discard_bytes = discard->capacity;
	if (!pg_yaap::buffer::YaapSharedSegmentRetire(dsa, buffer_state, arena_dp, discard_handle, true) ||
		DsaPointerIsValid(discard->payload_dp) ||
		pg_yaap::buffer::YaapBufferResidentBytes(buffer_state) != before_discard - discard_bytes)
		return fail("pg_yaap segment self-test discard retirement retained payload budget");

	pg_yaap::buffer::YaapSegmentedTdc string_tdc;
	pg_yaap::buffer::YaapSegmentedTdcInit(&string_tdc, arena_dp, InvalidDsaPointer,
		0, sizeof(pg_yaap::TdcStringRef), 2, 32);
	pg_yaap::buffer::YaapSegmentedRowHandle string_handle;
	pg_yaap::pipeline::TupleDataCollection *string_store = nullptr;
	uint8_t *string_row = nullptr;
	if (!pg_yaap::buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, &string_tdc,
		20, &string_handle, &string_store, &string_row))
		return fail("pg_yaap segment self-test string append failed");
	const char string_value[] = "segment-string"; /* 14B > 12B inline -> exercises TDC heap & rollover */
	pg_yaap::TdcStringRef string_ref{};
	if (!pg_yaap::pipeline::TupleDataCollectionStoreStringBytes(string_store,
		string_value, sizeof(string_value) - 1, &string_ref))
		return fail("pg_yaap segment self-test string heap append failed");
	std::memcpy(string_row, &string_ref, sizeof(string_ref));

	/* The second append must roll to a successor because the first string
	 * consumed part of the fixed heap budget. */
	if (!pg_yaap::buffer::YaapSegmentedTdcAppendWithHeap(dsa, buffer_state, &string_tdc,
		20, &string_handle, &string_store, &string_row))
		return fail("pg_yaap segment self-test heap rollover failed");
	if (!pg_yaap::pipeline::TupleDataCollectionStoreStringBytes(string_store,
		string_value, sizeof(string_value) - 1, &string_ref))
		return fail("pg_yaap segment self-test second string heap append failed");
	std::memcpy(string_row, &string_ref, sizeof(string_ref));
	if (string_tdc.segment_count != 2)
		return fail("pg_yaap segment self-test expected heap rollover");

	pg_yaap::buffer::YaapSegmentedTdcSealPublish(dsa, &string_tdc);
	auto *string_segment = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp,
		string_tdc.first);
	auto *string_tdc_store = string_segment != nullptr
		? static_cast<pg_yaap::pipeline::TupleDataCollection *>(
			dsa_get_address(dsa, string_segment->payload_dp)) : nullptr;
	pg_yaap::buffer::YaapSpillExtent string_extent{};
	if (string_tdc_store == nullptr || !pg_yaap::buffer::YaapSegmentedTdcSpill(
		string_tdc_store, &spill, &string_extent))
		return fail("pg_yaap segment self-test string spill failed");
	auto *string_reload = pg_yaap::buffer::YaapSegmentedTdcReload(string_extent,
		&spill, context, InvalidDsaPointer);
	if (string_reload == nullptr || pg_atomic_read_u32(&string_reload->heap_used) == 0)
		return fail("pg_yaap segment self-test string reload heap missing");
	const auto *reload_ref = reinterpret_cast<const pg_yaap::TdcStringRef *>(string_reload->rows);
	const char *reload_string = pg_yaap::TdcStringRefDataPtr(*reload_ref,
		reinterpret_cast<const char *>(pg_yaap::pipeline::TupleDataCollectionHeapConst(string_reload)));
	if (reload_string == nullptr || std::memcmp(reload_string, string_value,
		sizeof(string_value) - 1) != 0)
		return fail("pg_yaap segment self-test string reload mismatch");

	/* Raw shared-segment images must preserve the unused row-capacity gap
	 * before the heap, unlike the compact local TDC spill format above. */
	if (!pg_yaap::buffer::YaapSharedSegmentSpill(dsa, buffer_state, string_tdc.first,
		arena_dp, &spill, &string_extent) ||
		!pg_yaap::buffer::YaapSharedSegmentReload(dsa, buffer_state, string_tdc.first,
			arena_dp, &spill, string_extent))
		return fail("pg_yaap segment self-test shared string roundtrip failed");
	string_segment = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, arena_dp, string_tdc.first);
	string_reload = static_cast<pg_yaap::pipeline::TupleDataCollection *>(
		dsa_get_address(dsa, string_segment->payload_dp));
	reload_ref = reinterpret_cast<const pg_yaap::TdcStringRef *>(string_reload->rows);
	reload_string = pg_yaap::TdcStringRefDataPtr(*reload_ref,
		reinterpret_cast<const char *>(pg_yaap::pipeline::TupleDataCollectionHeapConst(string_reload)));
	if (reload_string == nullptr || std::memcmp(reload_string, string_value,
		sizeof(string_value) - 1) != 0)
		return fail("pg_yaap segment self-test shared string heap was truncated");

	/* Regression: publish_on_rotate=false must keep rotated non-tail pages in
	 * SEALED_LOCAL so arena eviction cannot spill pages referenced by a live
	 * Segmented AHT; SealPublish must then publish the entire chain. */
	{
		pg_yaap::buffer::YaapSegmentedTdc pinned_aht_tdc;
		pg_yaap::buffer::YaapSegmentedTdcInit(&pinned_aht_tdc, arena_dp,
			InvalidDsaPointer, 0, sizeof(int64_t), 2, 0);
		pinned_aht_tdc.publish_on_rotate = false;
		for (int64_t v = 0; v < 5; ++v)
		{
			pg_yaap::buffer::YaapSegmentedRowHandle rh{};
			pg_yaap::pipeline::TupleDataCollection *rs = nullptr;
			uint8_t *rp = nullptr;
			if (!pg_yaap::buffer::YaapSegmentedTdcAppend(dsa, buffer_state,
				&pinned_aht_tdc, &rh, &rs, &rp))
				return fail("pg_yaap segment self-test SEALED_LOCAL append failed");
			std::memcpy(rp, &v, sizeof(v));
		}
		if (pinned_aht_tdc.segment_count != 3)
			return fail("pg_yaap segment self-test expected 3 pages after rotation");
		auto *first_unpub = pg_yaap::buffer::YaapSharedSegmentResolve(
			dsa, arena_dp, pinned_aht_tdc.first);
		if (first_unpub == nullptr ||
			pg_atomic_read_u32(&first_unpub->state) !=
				static_cast<uint32_t>(pg_yaap::buffer::YaapSharedSegmentState::SEALED_LOCAL))
			return fail("pg_yaap segment self-test rotated page did not stay SEALED_LOCAL");
		pg_yaap::buffer::YaapSpillExtent unpub_extent{};
		if (pg_yaap::buffer::YaapSharedSegmentSpill(dsa, buffer_state,
			pinned_aht_tdc.first, arena_dp, &spill, &unpub_extent))
			return fail("pg_yaap segment self-test SEALED_LOCAL page was illegally spilled");

		pg_yaap::buffer::YaapSegmentedTdcSealPublish(dsa, &pinned_aht_tdc);
		/* Calling YaapSegmentSealPublishIfWritable again on already-PUBLISHED
		 * segments must be a race-safe no-op (no check-then-act failure). */
		pg_yaap::buffer::YaapSegmentSealPublishIfWritable(first_unpub);
		for (dsa_pointer dp = pg_yaap::buffer::YaapSegmentedTdcFirstDescDp(dsa, pinned_aht_tdc);
			 DsaPointerIsValid(dp);)
		{
			auto *seg = static_cast<pg_yaap::buffer::YaapSharedSegmentDesc *>(
				dsa_get_address(dsa, dp));
			if (seg == nullptr ||
				pg_atomic_read_u32(&seg->state) !=
					static_cast<uint32_t>(pg_yaap::buffer::YaapSharedSegmentState::PUBLISHED))
				return fail("pg_yaap segment self-test SealPublish left non-PUBLISHED page");
			dp = seg->chain_next_dp;
		}
		if (!pg_yaap::buffer::YaapSharedSegmentSpill(dsa, buffer_state,
			pinned_aht_tdc.first, arena_dp, &spill, &unpub_extent))
			return fail("pg_yaap segment self-test PUBLISHED page failed to spill");
		/* Calling YaapSegmentSealPublishIfWritable on a SPILLED segment must also
		 * remain a safe no-op and preserve the SPILLED state. */
		pg_yaap::buffer::YaapSegmentSealPublishIfWritable(first_unpub);
		if (pg_atomic_read_u32(&first_unpub->state) !=
			static_cast<uint32_t>(pg_yaap::buffer::YaapSharedSegmentState::SPILLED))
			return fail("pg_yaap segment self-test SealPublishIfWritable mutated SPILLED segment");
		pg_yaap::buffer::YaapSharedSegmentReadLease reload_lease;
		pg_yaap::buffer::YaapSegmentAcquireReadOrReload(
			dsa, buffer_state, arena_dp, InvalidDsaPointer, arena_dp,
			nullptr, context, first_unpub, pinned_aht_tdc.first, &reload_lease,
			[]() {}, "selftest acquire_or_reload", 16u, nullptr, &spill);
		if (!reload_lease.IsValid())
			return fail("pg_yaap segment self-test AcquireReadOrReload lease invalid");
		pg_yaap::buffer::YaapSharedSegmentReleaseRead(dsa, arena_dp, &reload_lease);
		pg_yaap::buffer::YaapSegmentedTdcDestroy(dsa, buffer_state, &pinned_aht_tdc);
	}

	pg_yaap::buffer::YaapSegmentedTdcDestroy(dsa, buffer_state, &string_tdc);
	pg_yaap::buffer::YaapSegmentedTdcDestroy(dsa, buffer_state, &tdc);
	dsa_free(dsa, shared_desc_dp);
	pg_yaap::buffer::YaapSharedSegmentArenaDestroy(dsa, buffer_state, arena_dp);
	if (pg_yaap::buffer::YaapBufferResidentBytes(buffer_state) != 0)
		return fail("pg_yaap segment self-test leaked resident budget");

	/* Verify WindowUnorderedKeyCounter budget charging, growth cap, conservative
	 * overflow admission, hot-key duplicate pruning, and Release() accounting. */
	{
		pg_yaap::buffer::YaapBufferSharedState kc_budget{};
		/* soft_limit = 512 KiB -> max_budget_bytes = 512 KiB / 16 = 32 KiB (2048 slots) */
		pg_yaap::buffer::YaapBufferSharedStateInit(&kc_budget, 512u * 1024u, 512u * 1024u);
		pg_yaap::pipeline::WindowUnorderedKeyCounter counter{CurrentMemoryContext};

		if (!counter.TryAdmit(42u, 2u, &kc_budget) ||
		    !counter.TryAdmit(42u, 2u, &kc_budget) ||
		    counter.TryAdmit(42u, 2u, &kc_budget))
			return fail("WindowUnorderedKeyCounter failed basic rank_limit admission");
		if (counter.capacity() != 1024u ||
		    counter.charged_bytes() != 1024u * sizeof(pg_yaap::pipeline::WindowUnorderedKeyCounter::Slot) ||
		    pg_yaap::buffer::YaapBufferResidentBytes(&kc_budget) != counter.charged_bytes())
			return fail("WindowUnorderedKeyCounter initial budget charge mismatch");

		for (uint64_t k = 100u; k < 5100u; ++k)
		{
			if (!counter.TryAdmit(k, 2u, &kc_budget))
				return fail("WindowUnorderedKeyCounter dropped distinct key under cap");
		}
		if (counter.capacity() != 2048u ||
		    counter.charged_bytes() != 32u * 1024u ||
		    pg_yaap::buffer::YaapBufferResidentBytes(&kc_budget) != 32u * 1024u)
			return fail("WindowUnorderedKeyCounter violated budget_ref / 16 growth cap");
		if (counter.TryAdmit(42u, 2u, &kc_budget))
			return fail("WindowUnorderedKeyCounter lost tracked hot key after rehash/cap");

		counter.Release();
		if (counter.capacity() != 0 || counter.charged_bytes() != 0 ||
		    pg_yaap::buffer::YaapBufferResidentBytes(&kc_budget) != 0)
			return fail("WindowUnorderedKeyCounter leaked resident budget after Release");

		pg_yaap::buffer::YaapBufferSharedState tiny_budget{};
		pg_yaap::buffer::YaapBufferSharedStateInit(&tiny_budget, 4u * 1024u, 4u * 1024u);
		for (int i = 0; i < 5; ++i)
		{
			if (!counter.TryAdmit(7u, 1u, &tiny_budget))
				return fail("WindowUnorderedKeyCounter rejected row when budget could not allocate table");
		}
		if (counter.capacity() != 0 || pg_yaap::buffer::YaapBufferResidentBytes(&tiny_budget) != 0)
			return fail("WindowUnorderedKeyCounter charged bytes despite failed initial charge");
	}

	/* Regression (F-01 / F-07): Verify real PostgreSQL ereport(ERROR) inside
	 * InvokePgKernelCall while holding a real LWLock restores InterruptHoldoffCount
	 * so RAII LWLockRelease() does not trip Assert(InterruptHoldoffCount > 0), and
	 * InvokePgCleanupNoThrow restores both InterruptHoldoffCount and
	 * CurrentMemoryContext when swallowing cleanup errors. */
	{
		const uint32 holdoff_before = InterruptHoldoffCount;
		const uint32 cancel_before = QueryCancelHoldoffCount;
		MemoryContext mcxt_before = CurrentMemoryContext;

		LWLock test_lock{};
		LWLockInitialize(&test_lock, GetSelftestDsaTrancheId());
		bool caught_expected = false;
		try
		{
			struct SelftestLwLockGuard {
				LWLock *lock = nullptr;
				bool held = false;
				explicit SelftestLwLockGuard(LWLock *l) : lock(l)
				{
					yaap::postgres::InvokePgKernelCall([&]() {
						LWLockAcquire(lock, LW_EXCLUSIVE);
					});
					held = true;
				}
				~SelftestLwLockGuard() noexcept
				{
					if (held && lock != nullptr)
					{
						LWLock *l = lock;
						held = false;
						lock = nullptr;
						yaap::postgres::InvokePgCleanupNoThrow([l]() {
							LWLockRelease(l);
						});
					}
				}
			} guard(&test_lock);

			yaap::postgres::InvokePgKernelCall([]() {
				ereport(ERROR,
					(errcode(ERRCODE_CONFIGURATION_LIMIT_EXCEEDED),
					 errmsg("pg_yaap selftest simulated PG error under LWLock")));
			});
		}
		catch (const yaap::postgres::PgKernelErrorException &e)
		{
			caught_expected = (e.sqlerrcode() == ERRCODE_CONFIGURATION_LIMIT_EXCEEDED);
		}
		if (!caught_expected)
			return fail("InvokePgKernelCall failed to propagate PG error under LWLock");
		if (InterruptHoldoffCount != holdoff_before ||
			QueryCancelHoldoffCount != cancel_before ||
			CurrentMemoryContext != mcxt_before)
			return fail("InvokePgKernelCall corrupted holdoff count or MemoryContext under LWLock");
		/* Lock must have been released cleanly during C++ unwind. */
		if (!LWLockConditionalAcquire(&test_lock, LW_EXCLUSIVE))
			return fail("LWLock was leaked across PG error unwind");
		LWLockRelease(&test_lock);

		/* InvokePgCleanupNoThrow under HoldInterrupts() (DestroyRuntimeDsm pattern). */
		pg_yaap::HoldInterrupts();
		yaap::postgres::InvokePgCleanupNoThrow([]() {
			ereport(ERROR, (errmsg("pg_yaap selftest simulated cleanup error")));
		});
		const bool cleanup_restored =
			(InterruptHoldoffCount == holdoff_before + 1u &&
			 QueryCancelHoldoffCount == cancel_before &&
			 CurrentMemoryContext == mcxt_before);
		pg_yaap::ResumeInterrupts();
		if (!cleanup_restored || InterruptHoldoffCount != holdoff_before)
			return fail("InvokePgCleanupNoThrow corrupted holdoff count or MemoryContext");
	}

	/* Regression (PR #298 follow-up): Dual free-lists (free_payload_segment_dp vs
	 * free_segment_dp) must prefer warm payload reuse even when empty-payload
	 * segments are retired on top, and ReleaseFreePayloads must drain all
	 * payload-bearing free descriptors directly into free_segment_dp with exact
	 * resident-byte accounting. */
	{
		pg_yaap::buffer::YaapBufferSharedState fl_budget{};
		pg_yaap::buffer::YaapBufferSharedStateInit(&fl_budget,
			64u * 1024u * 1024u, 48u * 1024u * 1024u);
		constexpr uint32_t kSegSize = 64u * 1024u;
		dsa_pointer fl_arena_dp = pg_yaap::buffer::YaapSharedSegmentArenaCreate(
			dsa, &fl_budget, 198, kSegSize);
		auto *fl_arena = pg_yaap::buffer::YaapSharedSegmentArenaResolve(dsa, fl_arena_dp);
		if (fl_arena == nullptr)
			return fail("dual freelist test arena resolve failed");

		constexpr size_t kTotalSegs = 12;
		pg_yaap::buffer::YaapSegmentHandle handles[kTotalSegs];
		for (size_t i = 0; i < kTotalSegs; ++i)
		{
			handles[i] = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
				dsa, &fl_budget, fl_arena_dp, 0, 0, false);
			auto *seg = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, fl_arena_dp, handles[i]);
			if (seg == nullptr)
				return fail("dual freelist test segment resolve failed");
			pg_yaap::buffer::YaapSharedSegmentSeal(seg);
			pg_yaap::buffer::YaapSharedSegmentPublish(seg);
		}
		/* Retire all 12: first 4 retain payloads on free_payload_segment_dp,
		 * remaining 8 evict payloads onto free_segment_dp. */
		for (size_t i = 0; i < kTotalSegs; ++i)
		{
			if (!pg_yaap::buffer::YaapSharedSegmentRetire(dsa, &fl_budget, fl_arena_dp, handles[i]))
				return fail("dual freelist test retire failed");
		}
		if (fl_arena->free_segment_count != kTotalSegs ||
		    pg_atomic_read_u32(&fl_arena->free_payload_count) != 4u ||
		    !DsaPointerIsValid(fl_arena->free_payload_segment_dp) ||
		    !DsaPointerIsValid(fl_arena->free_segment_dp))
			return fail("dual freelist counts/heads mismatch after retire");

		/* Allocate 1: must pop from free_payload_segment_dp (warm reuse, no extra bytes). */
		const uint64_t resident_before_warm = pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget);
		const auto warm_h = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
			dsa, &fl_budget, fl_arena_dp, 0, 0, false);
		if (pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget) != resident_before_warm ||
		    pg_atomic_read_u32(&fl_arena->free_payload_count) != 3u ||
		    fl_arena->free_segment_count != kTotalSegs - 1u)
			return fail("dual freelist allocate did not prefer warm payload reuse");

		/* ReleaseFreePayloads must drain the remaining 3 payload-bearing segments
		 * directly into free_segment_dp and release 3 * kSegSize bytes. */
		const uint64_t released = pg_yaap::buffer::YaapSharedSegmentArenaReleaseFreePayloads(
			dsa, &fl_budget, fl_arena_dp);
		if (released != 3ull * kSegSize ||
		    pg_atomic_read_u32(&fl_arena->free_payload_count) != 0u ||
		    DsaPointerIsValid(fl_arena->free_payload_segment_dp) ||
		    fl_arena->free_segment_count != kTotalSegs - 1u)
			return fail("dual freelist ReleaseFreePayloads accounting mismatch");

		/* Second call is an O(1) no-op. */
		if (pg_yaap::buffer::YaapSharedSegmentArenaReleaseFreePayloads(
			dsa, &fl_budget, fl_arena_dp) != 0)
			return fail("dual freelist second ReleaseFreePayloads was not a no-op");

		/* Allocate from empty free_segment_dp must reuse descriptor and charge kSegSize. */
		const uint64_t resident_before_cold = pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget);
		const auto cold_h = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
			dsa, &fl_budget, fl_arena_dp, 0, 0, false);
		if (!cold_h.IsValid() ||
		    pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget) != resident_before_cold + kSegSize ||
		    fl_arena->free_segment_count != kTotalSegs - 2u)
			return fail("dual freelist cold reuse failed");

		/* Regression: Even with >= 4 empty descriptors sitting on free_segment_dp
		 * (10 empty descriptors here), retiring active segments when
		 * free_payload_count < 4 and resident < soft_limit / 4 must replenish the
		 * warm payload cache rather than starving free_payload_segment_dp. */
		for (const auto &active_h : {warm_h, cold_h})
		{
			auto *seg = pg_yaap::buffer::YaapSharedSegmentResolve(dsa, fl_arena_dp, active_h);
			if (seg == nullptr)
				return fail("dual freelist active segment resolve failed");
			pg_yaap::buffer::YaapSharedSegmentSeal(seg);
			pg_yaap::buffer::YaapSharedSegmentPublish(seg);
			if (!pg_yaap::buffer::YaapSharedSegmentRetire(dsa, &fl_budget, fl_arena_dp, active_h))
				return fail("dual freelist second-round retire failed");
		}
		if (pg_atomic_read_u32(&fl_arena->free_payload_count) != 2u ||
		    !DsaPointerIsValid(fl_arena->free_payload_segment_dp) ||
		    fl_arena->free_segment_count != kTotalSegs)
			return fail("dual freelist warm cache starved by empty descriptor count");

		const uint64_t resident_before_rewarm = pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget);
		const auto rewarm_h = pg_yaap::buffer::YaapSharedSegmentArenaAllocate(
			dsa, &fl_budget, fl_arena_dp, 0, 0, false);
		if (!rewarm_h.IsValid() ||
		    pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget) != resident_before_rewarm ||
		    pg_atomic_read_u32(&fl_arena->free_payload_count) != 1u)
			return fail("dual freelist second-round warm allocate failed");

		pg_yaap::buffer::YaapSharedSegmentArenaDestroy(dsa, &fl_budget, fl_arena_dp);
		if (pg_yaap::buffer::YaapBufferResidentBytes(&fl_budget) != 0)
			return fail("dual freelist arena destroy leaked resident bytes");
	}
	return true;
}

}  // namespace

Datum
pg_yaap_segment_selftest(PG_FUNCTION_ARGS)
{
	(void) fcinfo;
	MemoryContext context = CurrentMemoryContext;
	dsa_area *dsa = dsa_create(GetSelftestDsaTrancheId());
	char errbuf[256] = {0};
	bool ok = false;

	PG_TRY();
	{
		ok = yaap::postgres::InvokeWithCppToPgBridge([&]() {
			return RunSegmentSelftestBody(context, dsa, errbuf, sizeof(errbuf));
		});
	}
	PG_CATCH();
	{
		dsa_detach(dsa);
		PG_RE_THROW();
	}
	PG_END_TRY();

	dsa_detach(dsa);
	if (!ok)
		ereport(ERROR, (errmsg("%s", errbuf)));
	PG_RETURN_BOOL(true);
}
