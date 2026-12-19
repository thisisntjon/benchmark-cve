"""Zero-dependency downstream harness adapters for UK AISI Inspect AI and EleutherAI lm-evaluation-harness."""
from __future__ import annotations

from ssr_benchmark_cve.adapters.inspect_ai import (
    InspectScore,
    bind_inspect_oracle_scorer,
    extract_python_code,
    filter_and_patch_inspect_samples,
    make_inspect_oracle_scorer,
    score_inspect_state_sync,
)
from ssr_benchmark_cve.adapters.lm_eval import (
    filter_lmeval_docs,
    grade_lmeval_result,
    process_docs_livecodebench,
    process_results_livecodebench,
)

__all__ = [
    "InspectScore",
    "bind_inspect_oracle_scorer",
    "extract_python_code",
    "filter_and_patch_inspect_samples",
    "make_inspect_oracle_scorer",
    "score_inspect_state_sync",
    "filter_lmeval_docs",
    "grade_lmeval_result",
    "process_docs_livecodebench",
    "process_results_livecodebench",
]
