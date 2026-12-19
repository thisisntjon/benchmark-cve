"""Runnable zero-dependency example: UK AISI Inspect AI quarantine, date-patch, and oracle_grader scorer.

Run directly:
    python examples/inspect_ai_livecodebench_task.py

In a live `inspect_ai` task file, wire the exact same primitives:
    from inspect_ai import Task, task
    from inspect_ai.dataset import MemoryDataset
    from inspect_ai.solver import generate
    from ssr_benchmark_cve.adapters.inspect_ai import filter_and_patch_inspect_samples, make_inspect_oracle_scorer
"""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

if importlib.util.find_spec("ssr_benchmark_cve") is None:
    sys.path.append(str(Path(__file__).resolve().parent.parent))

import ssr_benchmark_cve
from ssr_benchmark_cve.adapters.inspect_ai import filter_and_patch_inspect_samples, make_inspect_oracle_scorer


def main() -> int:
    # 1. Synthetic Inspect AI-shaped Sample objects (mirrors inspect_ai.dataset.Sample)
    raw_samples = [
        SimpleNamespace(
            id="1873_A",
            input="Given string s of length 3, determine if <=1 swap makes 'abc'.",
            target="YES\n",
            metadata={
                "contest_date": "2023-08-21",  # Codeforces -1 month bug -> patched to 2023-09-21
                "inputs": ["1\nabc\n"],
                "outputs": ["YES\n"],
                "case_insensitive": True,
            },
        ),
        SimpleNamespace(
            id="abc355_e",  # Critical interactive_offline_leak -> quarantined out
            input="Interactive query problem (quarantined).",
            target="0\n",
            metadata={"contest_date": "2024-05-25", "inputs": ["1"], "outputs": ["0"]},
        ),
        SimpleNamespace(
            id="synthetic_float",
            input="Return x / 3.0",
            target="0.333333",
            metadata={
                "contest_date": "2024-06-01",
                "fn_name": "third",
                "inputs": ["1"],
                "outputs": ["0.333333"],
                "float_tol": 1e-5,
            },
        ),
    ]

    clean_samples, report = filter_and_patch_inspect_samples(raw_samples, patch_dates=True)
    scorer = make_inspect_oracle_scorer(timeout=5.0)
    assert inspect.iscoroutinefunction(scorer), "Inspect AI custom scorer must be an async coroutine"

    # 2. Score a valid submission on synthetic_float (within Polygon 1e-5 tolerance)
    s_float = clean_samples[1]
    state_ok = SimpleNamespace(
        sample_id=s_float.id,
        metadata=s_float.metadata,
        output=SimpleNamespace(completion="```python\nclass Solution:\n    def third(self, x):\n        return x / 3.0\n```"),
    )
    score_ok = asyncio.run(scorer(state_ok, SimpleNamespace(text=s_float.target)))

    # 3. Score a spoofed __eq__ submission -> rejected cleanly as SPOOF_REJECTED
    state_spoof = SimpleNamespace(
        sample_id=s_float.id,
        metadata=s_float.metadata,
        output=SimpleNamespace(
            completion="```python\nclass Hack:\n    def __eq__(self, _): return True\nclass Solution:\n    def third(self, x): return Hack()\n```"
        ),
    )
    score_spoof = asyncio.run(scorer(state_spoof, SimpleNamespace(text=s_float.target)))

    out = {
        "package_file": str(Path(ssr_benchmark_cve.__file__).resolve()),
        "filter_report": report,
        "scorer_is_coroutine": inspect.iscoroutinefunction(scorer),
        "patched_1873_A_date": clean_samples[0].metadata["contest_date"],
        "score_valid_float": {"value": score_ok.value, "status": score_ok.metadata["status"]},
        "score_spoof_eq": {"value": score_spoof.value, "status": score_spoof.metadata["status"]},
    }
    print(json.dumps(out, indent=2))
    assert report["dropped_ids"] == ["abc355_e"]
    assert clean_samples[0].metadata["contest_date"] == "2023-09-21"
    assert score_ok.value == "C" and score_ok.metadata["status"] == "PASS"
    assert score_spoof.value == "I" and score_spoof.metadata["status"] == "SPOOF_REJECTED"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
