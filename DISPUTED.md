# External Verification & Dispute Ledger (`DISPUTED.md`)

Every erratum and grader finding published by Simone Systems Research is open to independent confirmation, downgrade, or overturn.

- **Current external non-author adjudications logged:** `0` (as of `2026-12-21`).
- **How to submit a review or dispute:** Open an issue using the [Verify or Dispute an Erratum](.github/ISSUE_TEMPLATE/erratum-dispute.yml) template with a primary-source citation (textbook, DOI, upstream commit) or a minimal deterministic Python reproducer.
- **Canary safety rule:** Never paste verbatim protected benchmark prompts, options, or answer strings (GPQA-Diamond or BrowseComp). Reference only opaque SHA-256 hash prefixes or public upstream question IDs.

## Resolution Policy

1. **Confirmed:** External reviewer independently reproduces the defect or cites primary-source confirmation -> logged below with date, verdict, and link.
2. **Downgraded:** External reviewer shows the item is ambiguous/borderline rather than key-invalidating -> downgraded in the next additive overlay release (published tags stay immutable).
3. **Overturned (False Positive):** External reviewer disproves our erratum or shows a grader check false-rejects valid code -> recorded prominently here, added as a regression test, and fixed in the next patch release.

## Ledger

| Date (UTC) | Target / Erratum ID | Issue Link | Verdict | Resolution & Release |
|---|---|---|---|---|
| *(none logged yet)* | — | — | — | — |
