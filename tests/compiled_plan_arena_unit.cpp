#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "plan/compiled_plan_arena.hpp"

namespace {

using namespace yaap::core;

struct alignas(64) TestHeader {
	uint32_t          magic;
	uint32_t          total_bytes;
	RelSlice<uint8_t> bytes_slice;
	RelSlice<uint64_t> u64_slice;
	FlatExprProgramDesc prog;
};

struct alignas(32) TestAligned32 {
	uint64_t a;
	uint64_t b;
	uint64_t c;
	uint64_t d;
};

static void
TestAlignmentAndRelocation()
{
	CompiledPlanArenaBuilder builder;
	TestHeader *hdr = builder.ReserveHeader<TestHeader>();
	hdr->magic = kCompiledPlanMagic;

	const std::vector<uint8_t> raw_bytes = {1, 2, 3, 4, 5};
	const std::vector<uint64_t> raw_u64 = {0x1122334455667788ULL, 0xCAFEBABE00000001ULL};
	const RelSlice<uint8_t> bytes_s = builder.AppendVector(raw_bytes);
	const RelSlice<uint64_t> u64_s = builder.AppendVector(raw_u64);
	const RelSlice<TestAligned32> a32_s = builder.AllocateSlice<TestAligned32>(2);
	TestAligned32 *a32 = builder.MutableSlicePtr(a32_s);
	a32[0] = {10, 20, 30, 40};
	a32[1] = {50, 60, 70, 80};

	ExprProgram prog;
	BoundExprDesc ed{};
	ed.output_slot = 3;
	prog.exprs.push_back(ed);
	SerializedExprStep st{};
	st.kind = StepKind::CONST_INT64;
	st.imm_u64 = 42;
	prog.steps.push_back(st);
	prog.const_bytes = {'h', 'e', 'l', 'l', 'o'};
	prog.host_func_blob = {0xAA, 0xBB, 0xCC};

	const FlatExprProgramDesc flat_prog = builder.PackExprProgram(prog);

	/* Re-acquire header pointer after potential buffer reallocation. */
	hdr = builder.MutableHeader<TestHeader>();
	hdr->bytes_slice = bytes_s;
	hdr->u64_slice = u64_s;
	hdr->prog = flat_prog;

	FrozenCompiledPlan frozen = builder.Freeze();
	assert(builder.IsFrozen());
	assert(!frozen.empty());
	assert(frozen.size() % kCompiledPlanAlignment == 0);
	assert(reinterpret_cast<uintptr_t>(frozen.data()) % kCompiledPlanAlignment == 0);

	/* Verify mutation after Freeze() is rejected. */
	bool threw_after_freeze = false;
	try {
		(void) builder.AllocateSlice<uint32_t>(1);
	} catch (const std::logic_error &) {
		threw_after_freeze = true;
	}
	assert(threw_after_freeze);

	/* Relocate via single memcpy into an independent 64B-aligned buffer. */
	AlignedByteBuffer relocated;
	relocated.ResizeZero(frozen.size());
	std::memcpy(relocated.data(), frozen.data(), frozen.size());
	assert(reinterpret_cast<uintptr_t>(relocated.data()) % kCompiledPlanAlignment == 0);

	const auto *rhdr = reinterpret_cast<const TestHeader *>(relocated.data());
	assert(rhdr->magic == kCompiledPlanMagic);
	const uint8_t *rb = rhdr->bytes_slice.Resolve(relocated.data(), frozen.size());
	assert(rb != nullptr && std::memcmp(rb, raw_bytes.data(), raw_bytes.size()) == 0);
	const uint64_t *ru = rhdr->u64_slice.Resolve(relocated.data(), frozen.size());
	assert(ru != nullptr && ru[0] == raw_u64[0] && ru[1] == raw_u64[1]);
	const TestAligned32 *ra32 = a32_s.Resolve(relocated.data(), frozen.size());
	assert(ra32 != nullptr && reinterpret_cast<uintptr_t>(ra32) % 32 == 0);
	assert(ra32[0].a == 10 && ra32[1].d == 80);

	const ExprProgram unpacked =
		CompiledPlanArenaBuilder::UnpackExprProgram(relocated.data(), frozen.size(), rhdr->prog);
	assert(unpacked.exprs.size() == 1 && unpacked.exprs[0].output_slot == 3);
	assert(unpacked.steps.size() == 1 && unpacked.steps[0].kind == StepKind::CONST_INT64 &&
	       unpacked.steps[0].imm_u64 == 42);
	assert(unpacked.const_bytes == prog.const_bytes);
	assert(unpacked.host_func_blob == prog.host_func_blob);
}

static void
TestOverflowRejection()
{
	CompiledPlanArenaBuilder small_builder(256);
	(void) small_builder.ReserveHeader<TestHeader>();
	bool threw = false;
	try {
		(void) small_builder.AllocateSlice<uint64_t>(64); /* 512 bytes > 256 */
	} catch (const std::overflow_error &) {
		threw = true;
	}
	assert(threw);

	bool threw_count = false;
	try {
		(void) small_builder.AllocateSlice<uint8_t>(static_cast<size_t>(UINT32_MAX) + 1ULL);
	} catch (const std::overflow_error &) {
		threw_count = true;
	}
	assert(threw_count);
}

}  // namespace

int
main()
{
	TestAlignmentAndRelocation();
	TestOverflowRejection();
	std::printf("compiled_plan_arena_unit: PASS\n");
	return 0;
}
