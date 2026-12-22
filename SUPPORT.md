# Support & Scope Policy

`ssr-benchmark-cve` is maintained as a focused, zero-dependency Python 3.11+ library by Jonathan Simone (Simone Systems Research).

## What Belongs in Issues & PRs

- **Reproducible grader defects & false positives/negatives** in `oracle_grader` or `testlog_guard` (include a minimal stdlib reproducer).
- **Disputes or confirmations of published errata rows** — use the structured [Erratum Dispute / Confirmation template](.github/ISSUE_TEMPLATE/erratum-dispute.yml) and see [`DISPUTED.md`](DISPUTED.md).
- **Adapter compatibility updates** for UK AISI Inspect AI, EleutherAI `lm-evaluation-harness`, or Harbor.

## Explicit Non-Goals & Scope Boundaries

- **Not a security sandbox:** `oracle_grader` provides subprocess timeout isolation and Python comparator hardening, not OS/container filesystem or network sandboxing. Untrusted agent code must still run inside an isolated container/VM.
- **Not a MITRE CVE numbering authority:** Advisory IDs identify reproducible benchmark-harness and dataset defects only.
- **Zero-text canary policy:** Never paste verbatim GPQA (`gpqa:4b24`) or BrowseComp prompts/answers into issues, PRs, or test fixtures.

## Response Expectations

Best-effort maintainer triage on GitHub Issues (typically within 7 days). Security-sensitive grader bypasses in upstream harnesses may be coordinated privately first via `jon@simoneresearch.com`.
