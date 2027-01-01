#!/usr/bin/env python3
"""Unit tests for scripts/check_pg_boundary_ratchet.py anti-PG-drift guardrails."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_pg_boundary_ratchet.py"


def load_ratchet_module():
    spec = importlib.util.spec_from_file_location(
        "check_pg_boundary_ratchet", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


RATCHET = load_ratchet_module()


class PgBoundaryRatchetUnitTests(unittest.TestCase):
    def _create_fixture_repo(self, tmp_dir: Path) -> None:
        (tmp_dir / "scripts").mkdir(parents=True, exist_ok=True)
        for _, rel_file in RATCHET.LOCKED_HOST_TYPES:
            src = REPO_ROOT / rel_file
            dst = tmp_dir / rel_file
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        for rel_dir in RATCHET.OPAQUE_VOID_SCAN_DIRS:
            src_dir = REPO_ROOT / rel_dir
            if not src_dir.exists():
                continue
            for p in src_dir.rglob("*"):
                if p.is_file() and p.suffix in (".h", ".hpp"):
                    dst = tmp_dir / p.relative_to(REPO_ROOT)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dst)

        (tmp_dir / "src/postgres/binding").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "src/postgres/binding/query_binder.cpp").write_text(
            "// read-only binder\nint BindDummy() { return 0; }\n",
            encoding="utf-8",
        )
        shutil.copy2(
            REPO_ROOT / "scripts/pg_boundary_ratchet.json",
            tmp_dir / "scripts/pg_boundary_ratchet.json",
        )

    def test_live_repository_passes_cleanly(self):
        manifest = str(REPO_ROOT / "scripts/pg_boundary_ratchet.json")
        self.assertEqual(
            RATCHET.check_manifest_ratchet(str(REPO_ROOT), manifest), []
        )
        self.assertEqual(RATCHET.check_source_invariants(str(REPO_ROOT)), [])

    def test_detects_added_host_runtime_bridge_virtual_hook(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            bridge_hdr = root / "src/core/functions/host_runtime_bridge.hpp"
            txt = bridge_hdr.read_text(encoding="utf-8")
            txt = txt.replace(
                "virtual ~HostRuntimeBridge() = default;",
                "virtual ~HostRuntimeBridge() = default;\n"
                "\tvirtual bool IsPgSpecialHack(uint32_t oid) const { return false; }",
            )
            bridge_hdr.write_text(txt, encoding="utf-8")

            errs = RATCHET.check_manifest_ratchet(
                str(root), str(root / "scripts/pg_boundary_ratchet.json")
            )
            self.assertEqual(len(errs), 1)
            self.assertIn("HostRuntimeBridge", errs[0])
            self.assertIn("IsPgSpecialHack", errs[0])

    def test_detects_added_exec_host_type_ops_callback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            ops_hdr = root / "src/executor/common/exec_host_ops.hpp"
            txt = ops_hdr.read_text(encoding="utf-8")
            txt = txt.replace(
                "void (*trace_log)(const char *msg) noexcept = nullptr;",
                "void (*trace_log)(const char *msg) noexcept = nullptr;\n"
                "\tbool (*pg_secret_backdoor)(void *pg_node) = nullptr;",
            )
            ops_hdr.write_text(txt, encoding="utf-8")

            errs = RATCHET.check_manifest_ratchet(
                str(root), str(root / "scripts/pg_boundary_ratchet.json")
            )
            self.assertEqual(len(errs), 1)
            self.assertIn("ExecHostTypeOps", errs[0])
            self.assertIn("pg_secret_backdoor", errs[0])

    def test_detects_added_edge_operator_factory_ops_callback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            fac_hdr = root / "src/executor/runtime/operator_factory.hpp"
            txt = fac_hdr.read_text(encoding="utf-8")
            txt = txt.replace(
                "YaapShmemPtr (*allocate_output_channel_payload)(YaapShmemArea *dsa) = nullptr;",
                "YaapShmemPtr (*allocate_output_channel_payload)(YaapShmemArea *dsa) = nullptr;\n"
                "\tvoid (*smuggled_pg_hook)(int oid) = nullptr;",
            )
            fac_hdr.write_text(txt, encoding="utf-8")

            errs = RATCHET.check_manifest_ratchet(
                str(root), str(root / "scripts/pg_boundary_ratchet.json")
            )
            self.assertEqual(len(errs), 1)
            self.assertIn("EdgeOperatorFactoryOps", errs[0])
            self.assertIn("smuggled_pg_hook", errs[0])

    def test_detects_smuggled_void_pointer_in_optimizer_header(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            opt_hdr = root / "src/optimizer/logical_operator.hpp"
            txt = opt_hdr.read_text(encoding="utf-8")
            txt += "\nstruct SmuggledPgHandle { void *raw_pg_query = nullptr; };\n"
            opt_hdr.write_text(txt, encoding="utf-8")

            errs = RATCHET.check_manifest_ratchet(
                str(root), str(root / "scripts/pg_boundary_ratchet.json")
            )
            self.assertEqual(len(errs), 1)
            self.assertIn("Unauthorized opaque void*", errs[0])
            self.assertIn("raw_pg_query", errs[0])

    def test_detects_extern_c_and_binding_ast_mutations(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            (root / "src/optimizer/smuggle.cpp").write_text(
                'extern "C" void *palloc(unsigned long sz);\n',
                encoding="utf-8",
            )
            (root / "src/postgres/binding/query_binder.cpp").write_text(
                "void BadBind(const Query *q) {\n"
                "  auto *mut = const_cast<Query *>(q);\n"
                "  (void) makeNode(TargetEntry);\n"
                "  (void) copyObject(mut);\n"
                "}\n",
                encoding="utf-8",
            )

            errs = RATCHET.check_source_invariants(str(root))
            joined = "\n".join(errs)
            self.assertIn('extern "C" declarations are forbidden', joined)
            self.assertIn("AST construction/mutation calls are forbidden", joined)
            self.assertIn("copyObject/copyObjectImpl in src/postgres/binding/", joined)
            self.assertIn("const_cast on PostgreSQL AST nodes", joined)

    def test_detects_pg_symbol_in_static_archive(self):
        cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
        ar = shutil.which("ar")
        if not cc or not ar:
            self.skipTest("C compiler or ar not available")

        with tempfile.TemporaryDirectory() as td:
            build_dir = Path(td)
            (build_dir / "src/core").mkdir(parents=True)
            (build_dir / "src/optimizer").mkdir(parents=True)

            clean_c = build_dir / "clean.c"
            clean_c.write_text("int yaap_clean_sym(void) { return 42; }\n", encoding="utf-8")
            bad_c = build_dir / "bad.c"
            bad_c.write_text(
                "extern void *palloc(unsigned long sz);\n"
                "void *yaap_bad_sym(void) { return palloc(16); }\n",
                encoding="utf-8",
            )
            clean_o = build_dir / "clean.o"
            bad_o = build_dir / "bad.o"
            subprocess.check_call([cc, "-c", str(clean_c), "-o", str(clean_o)])
            subprocess.check_call([cc, "-c", str(bad_c), "-o", str(bad_o)])

            for label, rel_path, required in RATCHET.STANDALONE_ARCHIVE_SPECS:
                if not required:
                    continue
                archive_dst = build_dir / rel_path
                archive_dst.parent.mkdir(parents=True, exist_ok=True)
                obj = bad_o if label == "libyaap_optimizer.a" else clean_o
                subprocess.check_call([ar, "rcs", str(archive_dst), str(obj)])

            errs = RATCHET.check_archive_symbols(str(build_dir))
            self.assertEqual(len(errs), 1)
            self.assertIn("libyaap_optimizer.a", errs[0])
            self.assertIn("palloc", errs[0])

    def test_pr_diff_monotonic_ratchet_blocks_relaxation_and_allows_tightening(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td)
            self._create_fixture_repo(repo)
            layer_sh = repo / "scripts/check_layer_deps.sh"
            layer_sh.write_text(
                '#!/usr/bin/env bash\n'
                'check_zero_matches "x" "y" --glob \'!src/postgres/**\' src/\n'
                'NON_EDGE_EXEC_ALLOWED_PG_HEADERS = {\n'
                '    "postgres.h",\n'
                '}\n'
                'check_module_line_budget "src/postgres/binding/query_binder.cpp" 900\n',
                encoding="utf-8",
            )

            git_env = dict(
                os.environ,
                GIT_AUTHOR_NAME="test",
                GIT_AUTHOR_EMAIL="test@example.com",
                GIT_COMMITTER_NAME="test",
                GIT_COMMITTER_EMAIL="test@example.com",
            )
            subprocess.check_call(["git", "init", "-q"], cwd=repo, env=git_env)
            subprocess.check_call(["git", "add", "."], cwd=repo, env=git_env)
            subprocess.check_call(
                ["git", "commit", "-q", "-m", "base"], cwd=repo, env=git_env
            )
            base_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()

            # 1. Tightening budget (900 -> 800) must PASS with zero expansions.
            subprocess.check_call(
                ["git", "checkout", "-q", "-b", "tighten"], cwd=repo, env=git_env
            )
            layer_sh.write_text(
                layer_sh.read_text(encoding="utf-8").replace(" 900", " 800"),
                encoding="utf-8",
            )
            subprocess.check_call(["git", "commit", "-qam", "tighten"], cwd=repo, env=git_env)
            expansions, _ = RATCHET.check_pr_diff_ratchet(str(repo), base_sha)
            self.assertEqual(expansions, [])

            # 2. Relaxing budget, adding !glob, adding PG header, adding new binder file,
            #    and bloating binding/ > +80 lines must ALL be flagged as ratchet expansions.
            layer_sh.write_text(
                '#!/usr/bin/env bash\n'
                'check_zero_matches "x" "y" --glob \'!src/postgres/**\' --glob \'!src/optimizer/hack.cpp\' src/\n'
                'NON_EDGE_EXEC_ALLOWED_PG_HEADERS = {\n'
                '    "postgres.h",\n'
                '    "catalog/pg_type.h",\n'
                '}\n'
                'check_module_line_budget "src/postgres/binding/query_binder.cpp" 1200\n',
                encoding="utf-8",
            )
            (repo / "src/postgres/binding/query_binder_hack.cpp").write_text(
                "\n".join(["// bloat line {}".format(i) for i in range(95)]) + "\n",
                encoding="utf-8",
            )
            manifest_path = repo / "scripts/pg_boundary_ratchet.json"
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest_data["opaque_void_header_allowlist"].append(
                "src/optimizer/hack.hpp::void *pg_ptr;"
            )
            manifest_path.write_text(
                json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8"
            )
            subprocess.check_call(["git", "add", "."], cwd=repo, env=git_env)
            subprocess.check_call(["git", "commit", "-qm", "relax"], cwd=repo, env=git_env)

            expansions, _ = RATCHET.check_pr_diff_ratchet(str(repo), base_sha)
            joined = "\n".join(expansions)
            self.assertIn("raised line budget", joined)
            self.assertIn("added new `!src/optimizer/hack.cpp` glob exemption", joined)
            self.assertIn("added PG header 'catalog/pg_type.h'", joined)
            self.assertIn("expanded opaque void* allowlist", joined)
            self.assertIn("New file added under thin read-only binder directory", joined)
            self.assertIn("exceeding the +80 net-line anti-bloat cap", joined)

    def test_missing_or_malformed_locked_type_reports_clean_fail_without_traceback(self):
        # 1. Renamed / missing locked host class must yield clean FAIL:, never a traceback.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            bridge_hdr = root / "src/core/functions/host_runtime_bridge.hpp"
            txt = bridge_hdr.read_text(encoding="utf-8").replace(
                "HostRuntimeBridge", "RenamedHostRuntimeBridge"
            )
            bridge_hdr.write_text(txt, encoding="utf-8")

            errs = RATCHET.check_manifest_ratchet(
                str(root), str(root / "scripts/pg_boundary_ratchet.json")
            )
            self.assertEqual(len(errs), 1)
            self.assertIn("HostRuntimeBridge", errs[0])
            self.assertIn("Could not find class/struct HostRuntimeBridge", errs[0])

            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--root-dir", str(root)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL:", proc.stderr)
            self.assertIn("HostRuntimeBridge", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

        # 2. Unbalanced braces in locked host struct must also report clean FAIL:.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            runtime_hdr = root / "src/executor/common/exec_host_runtime.hpp"
            runtime_hdr.write_text("struct ExecHostRuntimeOps {\n  int broken;\n", encoding="utf-8")

            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--root-dir", str(root)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL:", proc.stderr)
            self.assertIn("Unbalanced braces in class/struct ExecHostRuntimeOps", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)

        # 3. Malformed manifest JSON must report clean FAIL: without a traceback.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._create_fixture_repo(root)
            (root / "scripts/pg_boundary_ratchet.json").write_text(
                "{not valid json", encoding="utf-8"
            )

            proc = subprocess.run(
                [sys.executable, str(SCRIPT_PATH), "--root-dir", str(root)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                universal_newlines=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("FAIL:", proc.stderr)
            self.assertIn("Failed to load boundary ratchet manifest", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


if __name__ == "__main__":
    unittest.main()
