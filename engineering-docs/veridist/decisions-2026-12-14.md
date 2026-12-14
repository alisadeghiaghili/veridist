# Decisions recorded 2026-12-14

This record translates direct Ali Sadeghi Aghili decisions into ADR status
changes and operational commitments. It is decision evidence, not runtime
evidence that any capability is implemented or release-ready.

| Direct decision | ADR effect | Operational consequence |
| --- | --- | --- |
| Side track S4 (issue #132): implement the most complete form of the kernel approach — the maintainer delegated the decision as "the best form as the best architect, software designer, Python expert and statistician", 2026-12-14 | ADR-0025 Accepted | The array `cdf`/`sf`/`ppf` kernels of the normal, lognormal and gamma families become numpy-native, running the same verified scalar algorithms and calling the scalar kernels' own C math functions mapped element by element, so the array results stay bit for bit identical to the scalar path on every platform. Implemented in PR #153; the before/after benchmarks are recorded in issue #132 and the pull request. |
| The rejected alternatives stay rejected: the optional scipy extra (environment-dependent results) and the numpy-ufunc kernels under a 4-ulp budget (the first Linux CI run measured 5–11 ulp for `ppf(gamma)` because the bisection comparisons amplify a last-bit platform difference) | ADR-0025 | Loosening the tolerance to fit the observation is what ADR-0006's standard of work forbids; the procedure changed instead. The first CI run's measurement is recorded in ADR-0025's Evidence. |
| WP-12/WP-13 sequencing against WP-2..WP-9 — the decision due at the 2.4.0 release: WP-2 (censored goodness-of-fit and adequacy) proceeds next as the active work package toward 2.5.0; WP-12 (Polars-first data ergonomics) and WP-13 (distributed scale tier) follow according to capacity under the gap plan's parallelism clause, and WP-13's distributed-tier ADR is its first step now that the spike passed | — | The gap-closure plan's sequencing note and the E2/E6/E7 entries are updated to match; WP-2 starts test-first per the standard of work. |

## Status outcome

Accepted: ADR-0025.

The WP-12/WP-13 sequencing against WP-2..WP-9 is resolved (2026-12-14, above):
WP-2 proceeds next; WP-12/WP-13 follow according to capacity. The #131 fix
shipped inside 2.4.0 rather than as a 2.3.1 patch — visible in the 2.4.0
release notes, which record the trailing-blank-record fix alongside the
release.
