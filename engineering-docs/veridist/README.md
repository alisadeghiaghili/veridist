# Veridist design records

Home of veridist's design and decision documentation — engineering records,
not user documentation. They explain why the package is shaped the way it is;
they are not a capability reference and never authorize a public claim that
the user documentation does not make.

## Contents

| Path | Purpose |
| --- | --- |
| `adr/` | The architecture decision records ADR-0001 to ADR-0025 and their status index. `python/quality/adr-index.json` is the machine-readable id/title index that the coverage gate validates exception references against. |
| `conventions.md` | Engineering conventions, with the mixed authority stated in its own status header. |
| `decisions-2026-08-20.md` | The dated register translating direct maintainer decisions into ADR status changes. |
| `decisions-2026-12-12.md` | The second dated register: the 2.3.0 release plan, the Polars/Spark direction (ADR-0024), the publish gate, and the open decisions it leaves. |
| `decisions-2026-12-14.md` | The third dated register: the #132 kernel direction (ADR-0025), its rejected alternatives, and the decisions still pending. |
| `gap-closure-plan-2026-12.md` | The December 2026 internal gap-closure plan sequencing competitive gaps into evidence-gated work packages. |
| `v1-readiness.md`, `v1-roadmap.md`, `v1-test-plan.md` | The v1 readiness ledger, the 90-day delivery plan, and the v1 test plan. |
| `competitive-landscape.md`, `competitive-evidence-policy.md`, `competitive-feature-matrix.md`, `competitive-feature-matrix.csv` | The competitive-coverage strategy, its evidence policy, and its source-locked feature matrix. |
| `readme-design-policy.md`, `adoption-and-reputation-strategy.md` | The public README design policy and the adoption and reputation strategy. |
| `evidence/scale-csv-exponential-v1.md` | The historical SCALE-CSV-EXP-01 snapshot. Current machine-readable evidence is under `python/evidence/`. |
| `migration/README.md` | The contract for the legacy-salvage migration ledger; the ledger data lives in `python/quality/migration/`. |
| `architecture-2026-12.md` | The 2026-12-12 architecture mapping record: diagram, Architecture Diagnosis verdict, findings and coverage. |
| `architecture-diagram.html`, `architecture-diagnosis.html`, `analysis.config.json` | The interactive architecture diagram and the offline Architecture Diagnosis workbench it references, plus the scoped analysis config. |

## Status and history

ADRs keep their recorded status: `Proposed` records are working designs, not
authority to claim a capability publicly, and `Accepted` records are binding
until superseded. The status table in `adr/README.md` is the record of that
status, and `python/quality/adr-index.json` lists the same ids and titles.

These records originally lived under `docs/`. They were removed from the
repository in PR #100 (2026-10-09), which narrowed the published tree to user
documentation, and were restored under `engineering-docs/` from the repository
history unchanged except for path references updated to the layout after each
move. On 2026-12-12 they were consolidated into this `engineering-docs/veridist/`
folder; the 2026-12-14 records (ADR-0025 and the third decision register)
joined the same folder during that consolidation. No decision, status, or claim
in any record was changed by the move.
