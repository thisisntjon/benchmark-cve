"""Typed contracts for the SSR Benchmark-CVE Manifest v1.0 schema."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

SCHEMA_VERSION = "1.0.0"

Severity = Literal["Critical", "Minor", "DateOnly"]
NoveltyStatus = Literal["NOVEL_SSR", "CONCURRENT_OVERLAP", "KNOWN_ERRATA_UNMITIGATED"]
RecommendedAction = Literal["QUARANTINE", "PATCH_GRADER", "PATCH_DATE", "DOCUMENT"]
BenchmarkTask = Literal[
    "code_generation_lite",
    "self_repair",
    "code_execution_v2",
    "test_output_prediction",
]

VALID_SEVERITIES = frozenset({"Critical", "Minor", "DateOnly"})
VALID_NOVELTY = frozenset({"NOVEL_SSR", "CONCURRENT_OVERLAP", "KNOWN_ERRATA_UNMITIGATED"})
VALID_ACTIONS = frozenset({"QUARANTINE", "PATCH_GRADER", "PATCH_DATE", "DOCUMENT"})
VALID_TASKS = frozenset(
    {"code_generation_lite", "self_repair", "code_execution_v2", "test_output_prediction"}
)


@dataclass(frozen=True)
class ManifestMetadata:
    schema_version: str
    manifest_id: str
    generated_date: str
    publisher: str
    benchmark_repo: str
    benchmark_commit: str
    dataset_repo: str
    dataset_commit: str
    leaderboard_repo: str
    leaderboard_commit: str
    source_checksums: dict[str, str]
    corpus_sizes: dict[str, int]
    counts: dict[str, int]


@dataclass(frozen=True)
class CVEEntry:
    cve_id: str
    benchmark_task: BenchmarkTask
    version_tag: str
    item_ids: list[str]
    category: str
    subcategory: str
    severity: Literal["Critical", "Minor"]
    novelty_status: NoveltyStatus
    upstream_refs: list[str]
    recommended_action: RecommendedAction
    summary: str
    repro_cmd: str

    def validate(self) -> None:
        if self.benchmark_task not in VALID_TASKS:
            raise ValueError(f"Invalid benchmark_task: {self.benchmark_task}")
        if self.severity not in ("Critical", "Minor"):
            raise ValueError(f"Invalid CVE severity: {self.severity}")
        if self.novelty_status not in VALID_NOVELTY:
            raise ValueError(f"Invalid novelty_status: {self.novelty_status}")
        if self.recommended_action not in VALID_ACTIONS:
            raise ValueError(f"Invalid recommended_action: {self.recommended_action}")
        if not self.item_ids:
            raise ValueError(f"CVE {self.cve_id} must list at least one item_id")
        if "\u2014" in self.summary:
            raise ValueError(f"CVE {self.cve_id} summary contains an em dash")


@dataclass(frozen=True)
class ItemDefectRecord:
    qid: str
    title: str
    platform: str
    difficulty: str
    ver: str
    contest_id: str
    lcb_date: str
    severity: Severity
    categories: list[str]
    subcategories: list[str]
    cve_ids: list[str]
    defects: list[dict[str, str]]
    in_errata: bool
    novelty_status: NoveltyStatus
    frontier_avg: float
    frontier_max: float
    summary: str
    true_utc_date: str | None = None
    diff_days: int = 0

    def validate(self) -> None:
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"Invalid item severity for {self.qid}: {self.severity}")
        if self.novelty_status not in VALID_NOVELTY:
            raise ValueError(f"Invalid novelty_status for {self.qid}: {self.novelty_status}")
        if not self.cve_ids:
            raise ValueError(f"Item {self.qid} must link to at least one CVE ID")
        if "\u2014" in self.summary:
            raise ValueError(f"Item {self.qid} summary contains an em dash")


@dataclass(frozen=True)
class DatePatch:
    qid: str
    ver: str
    platform: str
    contest_id: str
    lcb_date: str
    true_utc_date: str
    diff_days: int
    readme_window_violation: bool
    note: str


@dataclass(frozen=True)
class ErrataFalsePositive:
    qid: str
    title: str
    upstream_claim: str
    verification_proof: str


def to_dict(obj: object) -> dict:
    return asdict(obj)
