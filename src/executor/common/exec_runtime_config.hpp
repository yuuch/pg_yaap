#pragma once

/*
 * executor/common/exec_runtime_config.hpp
 *
 * Immutable, trivially copyable snapshot of execution-time runtime settings
 * captured at the host extension entry boundary and propagated to parallel
 * background workers via PipelineDsmControl.
 *
 * src/executor/ must read execution settings from this snapshot (or from
 * PipelineDsmControl::runtime_config) instead of including
 * PostgreSQL GUC globals directly.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

extern "C++" {

namespace pg_yaap {

enum class ExecJitMode : uint8_t {
	OFF      = 0,
	AUTO     = 1,
	REQUIRED = 2,
};

enum class ExecTraceMode : uint8_t {
	OFF    = 0,
	BASIC  = 1,
	DETAIL = 2,
};

inline constexpr size_t kExecJitProviderMaxLen = 128;
inline constexpr size_t kExecPathMaxLen = 1024;

struct ExecRuntimeConfig {
	bool          trace_hooks = false;
	bool          trace_execution_path = false;
	bool          hash_join_partition_probe = true;
	bool          leader_participation = true;
	ExecJitMode   jit_mode = ExecJitMode::AUTO;
	ExecTraceMode trace_mode = ExecTraceMode::OFF;
	bool          can_write_server_files = false;
	uint8_t       _pad0 = 0;
	int32_t       parallel_max_workers = 1;
	int32_t       trace_buffer_mb = 8;
	int32_t       memory_limit_mb = 256;
	int32_t       memory_soft_limit_mb = -1;
	int32_t       dsa_memory_limit_mb = -1;
	int32_t       global_memory_limit_mb = 0;
	int32_t       runtime_dsa_tranche_id = 0;
	char          jit_provider[kExecJitProviderMaxLen] = "yaap_llvmjit";
	char          trace_output_dir[kExecPathMaxLen] = "";
	char          bgworker_library_path[kExecPathMaxLen] = "";
};

static_assert(std::is_trivially_copyable_v<ExecRuntimeConfig>,
              "ExecRuntimeConfig must remain trivially copyable for DSM sharing");

inline ExecRuntimeConfig &
MutableExecRuntimeConfigStorage() noexcept
{
	static ExecRuntimeConfig instance{};
	return instance;
}

inline const ExecRuntimeConfig &
GetExecRuntimeConfig() noexcept
{
	return MutableExecRuntimeConfigStorage();
}

inline void
SetExecRuntimeConfig(const ExecRuntimeConfig &cfg) noexcept
{
	MutableExecRuntimeConfigStorage() = cfg;
}

}  // namespace pg_yaap

}  // extern "C++"
