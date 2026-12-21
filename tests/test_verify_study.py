"""Unit tests for studies/score-shift-2026-12/verify_study.py checksum & distinct-filename integrity."""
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
STUDY_DIR = REPO_ROOT / "studies" / "score-shift-2026-12"
VERIFY_SCRIPT = STUDY_DIR / "verify_study.py"


def _load_verify_study_module():
    spec = importlib.util.spec_from_file_location("ssr_verify_study", VERIFY_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {VERIFY_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class TestVerifyStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not VERIFY_SCRIPT.is_file():
            raise unittest.SkipTest("studies/score-shift-2026-12/verify_study.py not present")
        cls.mod = _load_verify_study_module()

    def _copy_study_files(self, dest: Path) -> dict[str, str]:
        hashes: dict[str, str] = {}
        for fname in sorted(self.mod.EXPECTED_CHECKSUM_FILES):
            src = STUDY_DIR / fname
            dst = dest / fname
            shutil.copyfile(src, dst)
            hashes[fname] = _lf_sha256(dst)
        return hashes

    def test_verify_study_script_passes_normal_and_optimized_isolated(self) -> None:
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
                f"verify_study.py with flags={flags} failed:\n{proc.stdout}\n{proc.stderr}",
            )
            self.assertIn("ALL CHECKS PASSED: 816 model-item pairs", proc.stdout)

    def test_verify_checksums_passes_on_real_study_dir(self) -> None:
        self.mod.verify_checksums(str(STUDY_DIR))

    def test_verify_checksums_rejects_duplicate_filename_line(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study_files(tmp)
            # Repeat README.md in place of verify_study.py (still 4 valid lines total)
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(
                    [
                        f"{hashes['README.md']}  README.md",
                        f"{hashes['lcb_paired_outcomes.csv']}  lcb_paired_outcomes.csv",
                        f"{hashes['mmlu_pro_paired_outcomes.csv']}  mmlu_pro_paired_outcomes.csv",
                        f"{hashes['README.md']}  README.md",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(str(tmp))
            self.assertIn("Duplicate entry", str(ctx.exception))

    def test_verify_checksums_rejects_path_alias_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study_files(tmp)
            # Alias ./README.md in place of verify_study.py
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(
                    [
                        f"{hashes['README.md']}  README.md",
                        f"{hashes['lcb_paired_outcomes.csv']}  lcb_paired_outcomes.csv",
                        f"{hashes['mmlu_pro_paired_outcomes.csv']}  mmlu_pro_paired_outcomes.csv",
                        f"{hashes['README.md']}  ./README.md",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(str(tmp))
            self.assertIn("Duplicate entry", str(ctx.exception))

    def test_verify_checksums_rejects_missing_required_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study_files(tmp)
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(
                    [
                        f"{hashes['README.md']}  README.md",
                        f"{hashes['lcb_paired_outcomes.csv']}  lcb_paired_outcomes.csv",
                        f"{hashes['mmlu_pro_paired_outcomes.csv']}  mmlu_pro_paired_outcomes.csv",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(str(tmp))
            self.assertIn("Missing required checksummed files", str(ctx.exception))
            self.assertIn("verify_study.py", str(ctx.exception))

    def test_verify_checksums_rejects_unexpected_extra_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study_files(tmp)
            extra = tmp / "extra.txt"
            extra.write_text("decoy\n", encoding="utf-8")
            extra_hash = _lf_sha256(extra)
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(
                    [
                        f"{hashes['README.md']}  README.md",
                        f"{hashes['lcb_paired_outcomes.csv']}  lcb_paired_outcomes.csv",
                        f"{hashes['mmlu_pro_paired_outcomes.csv']}  mmlu_pro_paired_outcomes.csv",
                        f"{extra_hash}  extra.txt",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(str(tmp))
            self.assertIn("Unexpected file", str(ctx.exception))

    def test_verify_checksums_rejects_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            hashes = self._copy_study_files(tmp)
            (tmp / "lcb_paired_outcomes.csv").write_text("tampered\n", encoding="utf-8")
            (tmp / "SHA256SUMS.txt").write_text(
                "\n".join(f"{hashes[k]}  {k}" for k in sorted(hashes)) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit) as ctx:
                self.mod.verify_checksums(str(tmp))
            self.assertIn("SHA-256 mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
