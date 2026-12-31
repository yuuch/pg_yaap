#include "yaap_core_unit_common.hpp"

int
main()
{
	TestTypesAndRegistry();
	TestArithmeticAndNanComparisons();
	TestDatetimeCastsAndStrings();
	TestMaskedCaseShortCircuit();
	TestThreeValuedBoolean();
	TestIntegerOverflowAndAliasing();
	TestNanEdgeCasesAndU32AndLengths();
	TestDatetimeEdgeCasesAndBooleanAndLike();
	TestPhase1ATypesConjunctionInt128AndSparse();
	TestPhase1BFlatStringWriterAndRealOverflow();
	TestPhase1B2ValidityMaskKernels();
	TestPhase1B3NativeBanksAndInt128();
	TestPhase1C_T4_F5_F1();
	TestPhase1C_E2();
	TestPhase1C_F3();
	TestPhase1C_E1();
	TestPhase1D_SimdSelectAndDispatch();
	TestArchitectureReviewFixes();
	TestExprCompilerEndToEnd();
	TestOptimizerExplicitStatsProvider();
	TestAggStateKernels();
	TestDecimalStringParsing();
	TestDecimalRoundOverflowAndScalePromotion();
	TestLikeTrailingEscape();
	TestBug28InfinityDateAddSub();
	TestBug29ExtractInfiniteYearSpecial();
	TestBug30BpcharMixedComparisons();
	TestReviewFindingsCoreKernels();
	TestCrossTableOrEnvelopeAndUniqueKeyJoinStats();
	TestReviewFixesPass0FusionAndNonThrowing();
	TestSlicedPerRowScratchReuseAndSelect();
	TestArchAuditRemediationInvariants();
	TestArchReviewTransparentCastAndChar1Split();
	TestMainBranchReviewFixes();
	TestExprTypeSystemAuditFixes();
	TestCastReinterpretDecimalSpecialPropagation();
	std::printf("yaap_core_unit: ALL TESTS PASSED\n");
	return 0;
}
