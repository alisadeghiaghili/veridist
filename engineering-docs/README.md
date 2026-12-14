# Engineering documentation

This directory holds veridist's design and decision records: the architecture
decision records (ADRs), the engineering conventions, the dated decision
register, the competitive-coverage strategy and its evidence policy, the
historical evidence snapshot, the legacy-salvage ledger contract, and the v1
planning and readiness documents.

These records are engineering documentation, not user documentation. They
explain why the package is shaped the way it is; they are not a capability
reference and never authorize a public claim that the user documentation does
not make.

## Where user documentation lives

- `python/README*.md` — the package README in English, Persian, and German.
- `python/KNOWN_LIMITS*.md` — the release boundary in the same three locales.
- `python/docs/` — the Sphinx documentation and its locale catalogs, plus the
  migration guide from 2.0 and the checkpoint/resume guide.
- `python/CHANGELOG.md` — the package changelog.
- `docs/capability-guide*.md` and `docs/citing-veridist.md` — the repository
  capability guide and citation guide, in English, Persian, and German.

## Contents

| Path | Purpose |
| --- | --- |
| `adr/` | The architecture decision records ADR-0001 to ADR-0025 and their status index. `python/quality/adr-index.json` is the machine-readable id/title index that the coverage gate validates exception references against. |
| `conventions.md` | Engineering conventions, with the mixed authority stated in its own status header. |
| `decisions-2026-08-20.md` | The dated register translating direct maintainer decisions into ADR status changes. |
| `decisions-2026-12-12.md` | The second dated register: the 2.3.0 release plan, the Polars/Spark direction (ADR-0024), the publish gate, and the open decisions it leaves. |
| `decisions-2026-12-14.md` | The third dated register: the #132 kernel direction (ADR-0025), its rejected alternatives, and the decisions still pending. |
| `competitive-landscape.md`, `competitive-feature-matrix.md`, `competitive-feature-matrix.csv`, `competitive-evidence-policy.md` | The competitive-coverage strategy, its source-locked feature matrix, and the evidence policy gating competitive claims. |
| `gap-closure-plan-2026-12.md` | The December 2026 internal gap-closure plan sequencing competitive gaps into evidence-gated work packages. |
| `evidence/scale-csv-exponential-v1.md` | The historical SCALE-CSV-EXP-01 snapshot. Current machine-readable evidence is under `python/evidence/`. |
| `migration/README.md` | The contract for the legacy-salvage migration ledger; the ledger data lives in `python/quality/migration/`. |
| `v1-readiness.md`, `v1-roadmap.md`, `v1-test-plan.md` | The v1 readiness ledger, the 90-day delivery plan, and the v1 test plan. |
| `adoption-and-reputation-strategy.md`, `readme-design-policy.md` | The adoption and reputation strategy and the public README design policy. |

## Status and history

ADRs keep their recorded status: `Proposed` records are working designs, not
authority to claim a capability publicly, and `Accepted` records are binding
until superseded. The status table in `adr/README.md` is the record of that
status, and `python/quality/adr-index.json` lists the same ids and titles.

These records originally lived under `docs/`. They were removed from the
repository in PR #100 (2026-10-09), which narrowed the published tree to user
documentation, and were restored here from the repository history unchanged
except for:

- path references updated to the layout after the move (for example
  `docs/conventions.md` became `engineering-docs/conventions.md`);
- orientation notes on the two documents whose referenced data or artifacts
  moved or were superseded later (`migration/README.md` and
  `evidence/scale-csv-exponential-v1.md`).

No decision, status, or claim in any record was changed.
