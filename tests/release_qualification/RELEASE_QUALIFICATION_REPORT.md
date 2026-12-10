# pg_yaap Release Qualification Report

## 1. Release Gate Verdict

- **Release Gate Conclusion**: **PASS**
- **Summary**: All 3 memory-safety / undefined-behavior bugs initially caught by the ASan + UBSan sanitizer gate (**BUG-001**, **BUG-002**, **BUG-003**) have been fixed and verified. Re-running the full Release+JIT build, ASan+UBSan build, and PostgreSQL 18.3 differential/reliability suites produced **0 failures and 0 unexpected fallbacks**:
  - **ASan + UBSan (`build-asan-ubsan`)**: **8/8 PASS** (`Ok: 8, Fail: 0`)
  - **Release + JIT C++ Unit Tests (`build`)**: **8/8 PASS** (`Ok: 8, Fail: 0`)
  - **PostgreSQL 18.3 Qualification Suite (`run_qualification.py`)**: **138/138 PASS** (`unit` 1 + `corpus` 66 + `random` 50 + `mvcc` 4 + `parallel_spill` 7 + `fault_injection` 7 + `extension_stability` 3)
- **CI Release Gate**: `.github/workflows/release.yml` now invokes `.github/workflows/release-qualification.yml` via `workflow_call` (`profile: release`, `seed: '20261209'`) as a required prerequisite (`needs: [build, qualification]`) before publishing the GitHub Release. Any failure in compilation matrix, PG qualification, or ASan/UBSan immediately blocks release creation.

## 2. Test Environment & Baseline Metadata

| Field | Value |
| --- | --- |
| Worktree / Branch | `/Users/chenyunwen/sloud_ws/pg_yaap_release_qual` (`test/release-qualification`) |
| Base Git Commit SHA | `2c6f54b4fd4de8cfb333c558f0c3ecb0427b0013` (`Merge pull request #43 from yuuch/refactor/executor-hygiene`) |
| OS / Arch | macOS `arm64` (`Darwin 27.2.0`) |
| Compiler | Apple Clang `21.0.0` (`/Library/Developer/CommandLineTools/usr/bin/clang++`) |
| PostgreSQL Oracle | `PostgreSQL 18.3` (`/Users/chenyunwen/sloud_ws/pg_install/bin`, built with LLVM) |
| Build System | `meson 1.10.2`, `ninja 1.13.2`, `python3 3.14.3` |
| Random Seed | `20261209` |

## 3. Existing Test Audit & Coverage Gaps Addressed

Before adding new suites, the existing test infrastructure at `2c6f54b` was audited and executed as baseline:
- **Existing Meson tests (7/7 PASS)**: `pg_yaap_core_unit`, `pg_yaap_compiled_plan_arena_unit`, `pg_yaap_data_chunk_vector_unit`, `pg_yaap_pipeline_event_dag`, `pg_yaap_pipeline_task_queue`, `pg_yaap_execution_trace_unit`, `pg_yaap_layer_deps`.
- **Existing Python integration suites (4/4 PASS)**: `tests/phase0_correctness.py`, `tests/pipeline_scheduling.py`, `tests/read_stream.py`, `tests/delim_reuse.py`.
- **Gaps identified and closed**:
  1. Unified Release Gate with 10-category execution-path classification distinguishing `YAAP_PASS`, `EXPECTED_FALLBACK`, and `UNEXPECTED_FALLBACK`.
  2. `FrozenCompiledPlan` true relocation + compile-time destruction + multi-worker attach + immutability checksum unit test.
  3. `DataChunk<2048>` full boundary sweep (`0, 1, 2, N-1, N, N+1, 2N-1, 2N, 2N+1`) with non-contiguous/duplicate selection vectors and post-destruction string heap ownership test.
  4. Seeded randomized SQL differential + Ternary Logic Partitioning (TLP) + execution-mode invariance (`workers=1 vs 4`, `jit=off vs auto`, `hash_join_partition_probe=off vs on`) + auto-minimizer.
  5. Deterministic multi-session MVCC/isolation suite (`READ COMMITTED` / `REPEATABLE READ` / `SERIALIZABLE` / `SAVEPOINT` / HOT + TOAST + `VACUUM`).
  6. Tight-budget Spill correctness + temp-file cleanup verification (`PG == In-Memory == Spill`) and fault-injection recovery suite (`pg_cancel_backend`, `statement_timeout`, `lock_timeout`, post-abort recovery).
  7. ASan + UBSan sanitizer gate and tiered GitHub Actions Release Qualification workflow wired directly into `release.yml`.

## 4. Post-Fix Execution Results

| Suite / Gate | Scope | Passed | Expected Fallback | Failed | Status |
| --- | --- | ---: | ---: | ---: | --- |
| Existing Baseline Python Suites | `phase0_correctness`, `pipeline_scheduling`, `read_stream`, `delim_reuse` | 4 | 0 | 0 | **PASS** |
| C++ Unit Tests (`build`, Release+JIT) | 7 existing + new `pg_yaap_release_qual_core_compiler_unit` | 8 | 0 | 0 | **PASS** |
| **ASan + UBSan Sanitizers (`build-asan-ubsan`)** | All 8 C++ unit tests under `-Db_sanitize=address,undefined` | 8 | 0 | 0 | **PASS** |
| Deterministic SQL Correctness Corpus | Chunk boundaries, type extremes, 3VL, TOAST/HOT, wide table, all joins, aggs, windows, CTEs/recursive, error parity, expected fallbacks, mini TPC-H | 60 | 6 | 0 | **PASS** |
| Randomized SQL + Metamorphic (`seed=20261209`) | 40 seeded differential queries + 8 TLP + 2 mode-invariance checks | 50 | 0 | 0 | **PASS** |
| MVCC & Transaction Isolation | Uncommitted DML, COMMIT/ROLLBACK, SAVEPOINT, RR/SERIALIZABLE/RC, HOT+TOAST+VACUUM parallel | 4 | 0 | 0 | **PASS** |
| Parallel Workers, Spill & Concurrency | Workers `1/2/4/8` invariance, Hash Join/Agg/Sort tight-budget spill (`memory_limit=64`, `memory_soft_limit=1`) + 0 temp-file leaks, 4 concurrent readers + DML writer | 7 | 0 | 0 | **PASS** |
| Fault Injection & Recovery | Div-by-zero, int8 overflow, invalid cast, `statement_timeout`, active `pg_cancel_backend`, `lock_timeout`, same-session post-abort `ROLLBACK` | 7 | 0 | 0 | **PASS** |
| Extension Compatibility & Stability | `PREPARE`/`EXECUTE` (`force_generic_plan`) + DDL invalidation, non-superuser RLS, 40x repeated execution loop (0 temp files, clean PG log) | 3 | 0 | 0 | **PASS** |
| Build Compatibility (`-Djit=disabled`) | Clean build without LLVM JIT + smoke corpus verification | 13 | 0 | 0 | **PASS** |

## 5. Production Bugs Found, Fixed & Verified

### BUG-001 (P1 — Memory Safety / FIXED & VERIFIED): `stack-use-after-scope` in `TrimKernelFn`

- **Location**: `src/core/functions/kernels/string_kernels.cpp:606-612` (`yaap::core::kernels::TrimKernelFn`)
- **Detected By**: ASan (`build-asan-ubsan/tests/yaap_core_unit_test`, `TestPhase1BFlatStringWriterAndRealOverflow`)
- **Root Cause**: `EvalStringRef cr` was declared inside `if (has_chars)`. For inline strings (`len <= 12`), `EvalStringDataPtr(cr, ...)` returned a pointer to `cr.prefix` on the stack, which became dangling once the `if` scope exited before `eval_trim()` read `cp`.
- **Fix Applied**: Hoisted `EvalStringRef cr{};` out of `if (has_chars)` to match the lifetime of `sr`.

### BUG-002 (P1 — Memory Safety / FIXED & VERIFIED): `heap-buffer-overflow` in `GatherDictionaryValues` via `MaterializeDictionary`

- **Location**: `src/core/expression/eval_batch.hpp`, `src/core/expression/expr_executor.cpp`, `src/core/functions/kernels/kernel_common.hpp`, `src/core/functions/kernels/comparison_kernels.cpp`
- **Detected By**: ASan (`build-asan-ubsan/tests/yaap_core_unit_test`)
- **Root Cause**: `EvalBatch::MaterializeDictionary(slot)` unconditionally called `col.Flatten(chunk_->count)`. When a dictionary column had `batch.physical_count < chunk_->count` (e.g., sliced or selected batches in `ExprExecutor::Select` / kernel extraction), `GatherDictionaryValues` read past the allocated `sel` array bounds.
- **Fix Applied**: Added `MaterializeDictionary(uint16_t slot, uint16_t logical_count)` and `MaterializeConstant(uint16_t slot, uint16_t logical_count)` overloads in `eval_batch.hpp`, added the corresponding `EnsureMaterializedFlat` overload in `kernel_common.hpp`, and updated all call sites in `expr_executor.cpp`, `kernel_common.hpp`, and `comparison_kernels.cpp` to pass `batch.physical_count` / `count`.

### BUG-003 (P2 — Undefined Behavior / FIXED & VERIFIED): Signed Left Shift Overflow in `MakeWideIntBits`

- **Location**: `src/core/types/decimal.hpp:26` (`yaap::core::MakeWideIntBits` / `WideIntHigh64`)
- **Detected By**: UBSan (`left shift of negative value -6148914691236517206` in `build-asan-ubsan/tests/yaap_core_unit_test`)
- **Root Cause**: `MakeWideIntBits` performed `(static_cast<NumericWideInt>(hi) << 64)` on a signed `__int128` when `hi < 0`, which is C++ undefined behavior.
- **Fix Applied**: Switched bit assembly in `MakeWideIntBits` to unsigned 128-bit arithmetic `static_cast<NumericWideInt>((static_cast<unsigned __int128>(static_cast<uint64_t>(hi)) << 64) | static_cast<unsigned __int128>(lo))` and updated `WideIntHigh64` to use unsigned right shift.

## 6. Release Workflow Integration

- `.github/workflows/release-qualification.yml`: Exposes `workflow_call` (with `profile` default `'release'` and `seed` default `'20261209'`) in addition to `pull_request`, `schedule`, and `workflow_dispatch`.
- `.github/workflows/release.yml`:
  - Adds a `qualification` job calling `./.github/workflows/release-qualification.yml` with `profile: release`.
  - Sets `release` job `needs: [build, qualification]` so that any failure in the qualification matrix, PG differential/reliability tests, or ASan+UBSan gate fails the release workflow and prevents creating the GitHub Release.
  - Restricts `actions/download-artifact` in `release` with `pattern: release-ubuntu24.04-pg*` so qualification report artifacts are not bundled into release tarballs/checksums.
