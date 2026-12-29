#pragma once

#include "optimizer/logical_operator.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace yaap {

/*
 * Two-tier invariant levels inspired by Apache DataFusion:
 *  - Always: structural invariants that must hold at every intermediate state
 *    (e.g., unique TableIndex definitions, lexical CTE/Delim scopes, valid
 *    column bindings; unresolved dependent joins are still allowed).
 *  - Executable: full semantic invariants required after normalization and
 *    throughout logical/physical optimization (implies Always, and rejects
 *    unresolved dependent joins / unlowered shapes).
 */
enum class InvariantLevel : uint8_t {
	Always = 0,
	Executable = 1
};

struct LogicalPlanVerifyOptions {
	InvariantLevel level = InvariantLevel::Executable;
	bool check_types = true;
};

enum class SchemaCaptureStatus : uint8_t {
	Unsupported = 0,
	Known = 1,
	KnownEmpty = 2
};

/*
 * Lightweight root output schema snapshot used for O(root_cols) schema
 * conservation checks (column count, column names, and exact LogicalTypes)
 * across optimizer passes in both Release and Debug builds.
 */
struct LogicalRootSchema {
	SchemaCaptureStatus status = SchemaCaptureStatus::Unsupported;
	std::vector<core::LogicalType> types;
	std::vector<std::string> names;

	constexpr bool IsKnown() const noexcept
	{
		return status == SchemaCaptureStatus::Known ||
			   status == SchemaCaptureStatus::KnownEmpty;
	}
};

/*
 * Structural signature (node count + 64-bit structural FNV-1a hash) used to
 * detect A -> B -> A rewrite oscillation during multi-round normalization.
 */
struct LogicalPlanSignature {
	size_t node_count = 0;
	uint64_t plan_hash = 0;

	bool operator==(const LogicalPlanSignature &other) const noexcept
	{
		return node_count == other.node_count && plan_hash == other.plan_hash;
	}
};

struct LogicalPlanSignatureHash {
	size_t operator()(const LogicalPlanSignature &sig) const noexcept
	{
		return static_cast<size_t>(sig.plan_hash ^
								   (static_cast<uint64_t>(sig.node_count) * 0x9e3779b97f4a7c15ULL));
	}
};

/*
 * Verifies structural, lexical-scope, TableIndex-uniqueness, and column-binding
 * invariants across a LogicalOperator tree. Throws InternalPlanInvariantException
 * with the failing stage/pass name on any violation.
 */
void VerifyLogicalPlan(const LogicalOperator &root,
					   const char *stage_name,
					   const LogicalPlanVerifyOptions &opts = {});

LogicalRootSchema CaptureLogicalRootSchema(const LogicalOperator &root);

void AssertLogicalRootSchemaCompatible(const LogicalRootSchema &expected,
									   const LogicalRootSchema &actual,
									   const char *stage_name);

LogicalPlanSignature ComputeLogicalPlanSignature(const LogicalOperator &root) noexcept;

/*
 * Formats a compact, deterministic multi-line tree representation of a
 * LogicalOperator plan for trace logging and per-pass optimizer diffs.
 */
std::string FormatLogicalPlanTree(const LogicalOperator &root);

}  // namespace yaap
