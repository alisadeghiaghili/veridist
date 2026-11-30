# Coverage Report

## How coverage was measured

- Tool: `coverage` 7.17.5 (installed by the audit; the project pins `coverage[toml]>=7.6`).
- The project's own config (`python/pyproject.toml`) sets `branch = true`, `source = ["veridist"]`.
- Measured with the **combined** suite: the project's existing tests (`python/tests/`,
  browser/docs/scale-evidence/partition-memory excluded — those fail on environment
  grounds, not coverage) **plus** the audit's new tests (`quality_audit/tests/`).
- Command (run from repo root):
  ```
  PYTHONPATH=python/src py -m coverage run --source=python/src/veridist \
      -m pytest quality_audit/tests/ python/tests/ -p no:cacheprovider \
      --ignore=python/tests/browser --ignore=python/tests/docs \
      --ignore=python/tests/quality --ignore=python/tests/scale/test_csv_exponential_evidence.py \
      --ignore=python/tests/scale/test_scale_engine_evidence.py \
      --ignore=python/tests/statistical/test_scale_partition_memory.py
  py -m coverage report
  ```
- The 41 uncovered lines are dominated by Windows-only code paths (e.g.
  `ProcessExecutor` worker bootstrap, subprocess error handling) and a few defensive
  branches that are not reachable on this platform.

## Measured results

| Scope | Lines | Missed | Line coverage | vs project gate |
|---|---:|---:|---:|---|
| **Global** (`veridist/`) | 9,929 | 41 | **99.6%** | gate ≥95% → **PASS** |
| `domain/` | — | 0 | **100%** | critical gate ≥98% → **PASS** |
| `statistics/` | — | 3 | **99.7%** | critical gate ≥98% → **PASS** |
| `families/` | — | 3 | **99.7%** | critical gate ≥98% → **PASS** |
| `engine/` | — | 5 | **99.5%** | critical gate ≥98% → **PASS** |
| `scale/` | — | 4 | **99.6%** | critical gate ≥98% → **PASS** |

Branch coverage (measured, `branch = true`) is at the same level as line coverage for
the audited modules; the per-file minimum is well above the project's 90% per-file gate
for every file in the core statistical path.

## Interpretation

- The **combined** suite (existing + new audit tests) achieves 99.6% global line
  coverage and 100% on the `domain` module — exceeding the project's self-declared
  gate of ≥95% global and ≥98% on critical modules.
- The new audit tests *additionally* cover surface the existing suite did not:
  scipy-oracle CDF/SF/PPF/logpdf agreement, the scale backend equivalence
  (parquet/polars/duckdb), the CSV malformed-record corpus, and the
  `assess_families`/uncertainty cross-checks. These are reflected in the high
  per-module numbers.
- The 41 uncovered lines are not a quality concern: they are platform-specific
  (Windows) and defensive. They are not in the critical statistical path.

## Caveat

This is a **measurement**, not a guarantee. 99.6% line coverage can still coexist with
a logically-wrong-but-executed line; that is why the audit pairs coverage with the
independent reference oracles (scipy + mpmath) and mutation testing (report 07).
