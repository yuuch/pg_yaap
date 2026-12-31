#ifndef YAAP_CORE_UNIT_COMMON_HPP
#define YAAP_CORE_UNIT_COMMON_HPP

#include "eval/eval_batch.hpp"
#include "expression/expression.hpp"
#include "expression/expr_compiler.hpp"
#include "expression/expr_executor.hpp"
#include "optimizer/analysis/expression_identity.hpp"
#include "optimizer/analysis/expression_properties.hpp"
#include "optimizer/analysis/logical_properties.hpp"
#include "optimizer/logical_operator.hpp"
#include "optimizer/rewrite/constant_null_folding.hpp"
#include "optimizer/rewrite/filter_rewrite_utils.hpp"
#include "optimizer/rules/aggregation/scalar_aggregate_fusion.hpp"
#include "optimizer/rules/common_subplan/common_subplan_elimination.hpp"
#include "optimizer/rules/logical_optimizer.hpp"
#include "optimizer/rules/predicate/predicate_propagation.hpp"
#include "optimizer/rules/predicate/scan_filter_folding.hpp"
#include "optimizer/statistics/relation_statistics.hpp"
#include "functions/host_runtime_bridge.hpp"
#include "functions/function_registry.hpp"
#include "functions/kernels/agg_state_kernels.hpp"
#include "functions/kernels/in_const_set.hpp"
#include "functions/kernels/kernel_common.hpp"
#include "functions/kernels/like_match.hpp"
#include "types/decimal.hpp"
#include "types/external_type.hpp"
#include "types/logical_type.hpp"
#include "util/bitmask_util.hpp"
#include "util/simd_dispatch.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace yaap::core;

namespace {

static constexpr uint16_t kTestChunkCap = kDefaultChunkCapacity;

struct TestEvalBatchArenaStorage {
	DataChunk<kDefaultChunkCapacity> chunk;
	ExprScratchBank scratch;

	TestEvalBatchArenaStorage()
	{
		chunk.count = kTestChunkCap;
	}
};

class TestEvalBatchArena final : private TestEvalBatchArenaStorage, public EvalBatchArena {
public:
	uint16_t &phys_count;

	TestEvalBatchArena()
		: TestEvalBatchArenaStorage(),
		  EvalBatchArena(chunk, &scratch),
		  phys_count(chunk.count)
	{
	}
};

inline std::string
ReadStr(const TestEvalBatchArena &arena, const EvalBatch &batch, uint8_t slot, uint16_t row)
{
	if (arena.IsConstant(slot))
	{
		const EvalStringRef r = arena.ConstantString(slot);
		return std::string(batch.GetStringPtr(r), r.len);
	}
	const EvalStringRef r = arena.TryStringSlot(slot)[row];
	return std::string(batch.GetStringPtr(r), r.len);
}

inline bool
SlotIsNull(const TestEvalBatchArena &arena, uint8_t slot, uint16_t row) noexcept
{
	const EvalValidityMask *v = arena.TryValiditySlot(slot);
	return v != nullptr && v->row_is_null(row);
}


}  // namespace

void TestTypesAndRegistry();
void TestArithmeticAndNanComparisons();
void TestDatetimeCastsAndStrings();
void TestMaskedCaseShortCircuit();
void TestThreeValuedBoolean();
void TestIntegerOverflowAndAliasing();
void TestNanEdgeCasesAndU32AndLengths();
void TestDatetimeEdgeCasesAndBooleanAndLike();
void TestPhase1ATypesConjunctionInt128AndSparse();
void TestPhase1BFlatStringWriterAndRealOverflow();
void TestPhase1B2ValidityMaskKernels();
void TestPhase1B3NativeBanksAndInt128();
void TestPhase1C_T4_F5_F1();
void TestPhase1C_E2();
void TestPhase1C_F3();
void TestPhase1C_E1();
void TestPhase1D_SimdSelectAndDispatch();
void TestArchitectureReviewFixes();
void TestExprCompilerEndToEnd();
void TestOptimizerExplicitStatsProvider();
void TestAggStateKernels();
void TestDecimalStringParsing();
void TestDecimalRoundOverflowAndScalePromotion();
void TestLikeTrailingEscape();
void TestBug28InfinityDateAddSub();
void TestBug29ExtractInfiniteYearSpecial();
void TestBug30BpcharMixedComparisons();
void TestReviewFindingsCoreKernels();
void TestCrossTableOrEnvelopeAndUniqueKeyJoinStats();
void TestReviewFixesPass0FusionAndNonThrowing();
void TestSlicedPerRowScratchReuseAndSelect();
void TestArchAuditRemediationInvariants();
void TestArchReviewTransparentCastAndChar1Split();
void TestMainBranchReviewFixes();
void TestExprTypeSystemAuditFixes();
void TestCastReinterpretDecimalSpecialPropagation();

#endif  // YAAP_CORE_UNIT_COMMON_HPP
