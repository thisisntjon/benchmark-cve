"""Runnable zero-dependency example: EleutherAI lm-evaluation-harness process_docs & process_results hooks.

Run directly:
    python examples/lm_eval_livecodebench_hook.py

In an lm-evaluation-harness YAML task config (e.g., LiveCodeBench #4735):
    process_docs: !function ssr_benchmark_cve.adapters.lm_eval.process_docs_livecodebench
    process_results: !function ssr_benchmark_cve.adapters.lm_eval.process_results_livecodebench
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

if importlib.util.find_spec("ssr_benchmark_cve") is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

import ssr_benchmark_cve
from ssr_benchmark_cve.adapters.lm_eval import (
    grade_lmeval_result,
    process_docs_livecodebench,
    process_results_livecodebench,
)


def main() -> int:
    docs = [
        {
            "question_id": "1873_A",
            "contest_date": "2023-08-21",  # Codeforces -1 month bug -> patched to 2023-09-21
            "inputs": ["2\nabc\ncba\n"],
            "outputs": ["YES\nYES\n"],
            "case_insensitive": True,
        },
        {
            "question_id": "3344",  # Critical corrupted_test_input -> quarantined out
            "contest_date": "2024-03-31",
            "inputs": ["[[0, 0]]"],
            "outputs": ["0"],
        },
    ]

    clean_docs = process_docs_livecodebench(docs)
    assert len(clean_docs) == 1
    assert clean_docs[0]["question_id"] == "1873_A"
    assert clean_docs[0]["contest_date"] == "2023-09-21"

    # Valid fast-I/O solution using sys.stdin.buffer.readline() + lowercase "yes"
    valid_gen = (
        "```python\n"
        "import sys\n"
        "rl = sys.stdin.buffer.readline\n"
        "t = int(rl())\n"
        "for _ in range(t):\n"
        "    s = rl().decode().strip()\n"
        "    print('yes' if (s[0]=='a' or s[1]=='b' or s[2]=='c') else 'no')\n"
        "```"
    )
    metric_pass = process_results_livecodebench(clean_docs[0], [valid_gen])
    metric_quarantined = process_results_livecodebench(docs[1], ["```python\nprint(0)\n```"])
    diag_pass = grade_lmeval_result(clean_docs[0], [valid_gen])
    diag_quarantined = grade_lmeval_result(docs[1], ["```python\nprint(0)\n```"])

    out = {
        "package_file": str(Path(ssr_benchmark_cve.__file__).resolve()),
        "clean_doc_ids": [d["question_id"] for d in clean_docs],
        "patched_1873_A_date": clean_docs[0]["contest_date"],
        "lm_eval_metric_pass": metric_pass,
        "lm_eval_metric_quarantined": metric_quarantined,
        "valid_fast_io_diagnostic": diag_pass,
        "quarantined_refusal_diagnostic": diag_quarantined,
    }
    print(json.dumps(out, indent=2))
    assert metric_pass == {"pass@1": 1.0}
    assert metric_quarantined == {"pass@1": 0.0}
    assert diag_pass["pass@1"] == 1.0 and diag_pass["status"] == "PASS"
    assert diag_quarantined["pass@1"] == 0.0 and diag_quarantined["quarantined"] is True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
