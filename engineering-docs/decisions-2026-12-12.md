# Decisions recorded 2026-12-12

This record translates direct Ali Sadeghi decisions into ADR status changes and
operational commitments. It is decision evidence, not runtime evidence that any
capability is implemented or release-ready.

| Direct decision | ADR effect | Operational consequence |
| --- | --- | --- |
| Release option A: ship current `main` as 2.3.0 first, WP-1 onward follows the revised mapping | — (release plan) | 2.3.0 tagged `v2.3.0` on `9c9fa86` (2026-12-12) without WP-1 code; the WP-1 censored vertical rides 2.4.0. |
| New direction: WP-12 (Polars-first data ergonomics) and WP-13 (distributed scale tier via PySpark) enter the plan | ADR-0024 Accepted | Four-layer architecture: numpy core unchanged, scale engine unchanged, Polars ergonomics layer, Spark optional extra. Recorded in the gap-closure plan (Phase 5). |
| PySpark integration stays narrow: map-side exact sufficient statistics, driver-side merge with the existing exact-merge machinery | ADR-0024 | Effort M, not L; the cluster's operational complexity belongs to the user's platform; the first step is the spike (integer aggregation through PySpark workers, bit-identical to the native state). |
| The WP-13 spike passed: exact integer aggregation through PySpark workers is bit-identical to the native state | ADR-0024 | Spike of 2026-12-12 (pyspark 3.5.10, CPython 3.12, Java 8, `local[2]`; 200k rows, 66,666 censored): count, the 1102-bit time and event unit sums, and the closed-form censored rate (`0.0006664231422679787`) all match the native scale engine exactly. The narrow map-side design is confirmed; the distributed-tier ADR can proceed without further de-risking. |
| The `pypi` environment gains a required-reviewer gate | — | No PyPI publish without the maintainer's explicit approval in the GitHub UI; `can_admins_bypass=false`. |
| Release assets are rebuilt and verified by the release-assets workflow, not downloaded; the publish workflow gains a dispatch path | — (#144) | A GITHUB_TOKEN-created release does not trigger other workflows, so the release-assets workflow dispatches the publish explicitly after creating the release. |
| The internal `ado` mirror receives none of this work | — | GitHub `origin` only (gap-plan E5 resolved). |
| Issue #131 (CSV trailing blank record) fixed TDD and rides 2.4.0 | — | PR #146; the 2.3.1 patch alternative stays open for the maintainer. |
| Issue #132 (kernel performance) becomes side track S4; the approach is not decided | — | Options recorded with the issue: vectorized near-exact kernels (contract change, ADR needed), scalar micro-optimization (safe, limited), or an optional scipy extra. No implementation until the maintainer decides. |

## Status outcome

Accepted: ADR-0024.

Pending maintainer decisions: the #132 kernel approach (S4); the WP-12/WP-13
sequencing against WP-2..WP-9 (due at the 2.4.0 release); whether the #131 fix
ships as a 2.3.1 patch or rides 2.4.0. The WP-13 distributed-tier ADR follows
the spike result — the spike passed (2026-12-12), so the ADR is unblocked.