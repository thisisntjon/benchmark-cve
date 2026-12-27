"""Unit tests for studies/frontier-eee-2026-12/verify_frontier_study.py integrity and recomputation."""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDY_DIR = REPO_ROOT / "studies" / "frontier-eee-2026-12"
VERIFY_SCRIPT = STUDY_DIR / "verify_frontier_study.py"


def _load_verifier():
    spec = importlib.util.spec_from_file_location("ssr_verify_frontier_study", VERIFY_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {VERIFY_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class TestVerifyFrontierStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not VERIFY_SCRIPT.is_file():
            raise unittest.SkipTest("studies/frontier-eee-2026-12/verify_frontier_study.py not present")
        cls.mod = _load_verifier()

    def _copy_study(self, dest: Path) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for fname in sorted(self.mod.EXPECTED_SUM_FILES):
            src = STUDY_DIR / fname
            dst = dest / fname
            shutil.copyfile(src, dst)
            hashes[fname] = _lf_sha256(dst)
        return hashes

    def test_verify_frontier_study_passes_normal_and_optimized_isolated(self) -> None:
        for flags in ([], ["-O", "-I"]):
            proc = subprocess.run(
                [sys.executable, *flags, str(VERIFY_SCRIPT)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"verify_frontier_study.py flags={flags} failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertIn("ALL FRONTIER STUDY CHECKS PASSED", proc.stdout)
            self.assertIn("214/216 pairs", proc.stdout)
            self.assertIn("68 from 6 const 0/14 rekeys", proc.stdout)
            self.assertIn("z=0.08 / z=0.27", proc.stdout)

    def test_verify_checksums_rejects_path_alias_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study(tmp)
            names = sorted(hashes)
            lines = [f"{hashes[n]}  {n}" for n in names[:-1]]
            lines.append(f"{hashes[names[0]]}  ./{names[0]}")
            (tmp / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(tmp)
            self.assertIn("Duplicate entry", str(ctx.exception))

    def test_verify_checksums_rejects_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study(tmp)
            (tmp / "FRONTIER_EEE_STUDY_REPORT.md").write_text("tampered\n", encoding="utf-8")
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(f"{hashes[k]}  {k}" for k in sorted(hashes)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(tmp)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_verify_canary_firewall_blocks_gpqa_canary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._copy_study(tmp)
            (tmp / "FRONTIER_EEE_STUDY_REPORT.md").write_text(
                "leaked gpqa:4b24 canary\n", encoding="utf-8"
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_canary_firewall(tmp)
            self.assertIn("Canary/forbidden string", str(ctx.exception))

    def test_verify_study_rejects_non_rfc8259_nan_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            bad = tmp / "bad.json"
            bad.write_text('{"irt_beta": NaN}\n', encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                self.mod._load_strict_json(bad)
            self.assertIn("Non-RFC-8259 JSON token rejected", str(ctx.exception))

    def test_study_runner_has_no_python_opt_strippable_asserts(self) -> None:
        import ast

        tree = ast.parse((STUDY_DIR / "run_frontier_eee_study.py").read_text(encoding="utf-8"))
        assert_lines = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(assert_lines, [], f"assert statements stripped under python -O: {assert_lines}")


if __name__ == "__main__":
    unittest.main()
