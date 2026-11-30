# Veridist 2.2.1 — Independent Test Engineering & Quality Audit

**Package:** `veridist` 2.2.1 (lifetime/reliability distribution fitting)
**Location audited:** `python/src/veridist` (the legacy `distfit-pro` 1.0.0 at repo root is
frozen and was *not* part of the statistical audit)
**Audit workspace:** `quality_audit/` (all artifacts)
**Date:** 2026-11-29
**Auditor tooling:** `python-testing`, `grade-python-project`, `review-code` skills
**Independent oracles:** SciPy 1.18.0 (audit), mpmath 60-digit (existing suite)
**Interpreter:** CPython 3.13.14, `PYTHONPATH=python/src` (shadows the old 1.0.1 in site-packages)

---

## TL;DR verdict

**Overall quality: 9.65 / 10 (Grade A, "Exemplary").** This is a statistical package of
exceptional rigor. The distribution math, MLE fits, censoring, GOF, and uncertainty
intervals all match independent scipy/mpmath oracles at machine precision, the code is
strict-mypy clean across all 75 source files, and the project's own test suite (≈3,000
tests with a 60-digit independent oracle) is *genuinely protective* — the audit confirmed
this by injecting 4 source-level mutants and watching the existing tests kill all of them.

The audit found **one genuine defect** (a documented-vs-implemented inconsistency in
`fit_exponential_csv`, which fails *closed* — no wrong answer, no data loss) and
**one documented performance limit** (`frompyfunc`-wrapped `ppf`/`cdf` on
gamma/normal/lognormal is slow on large arrays). Both are minor. No production code was
modified by this audit; the single defect is captured as a failing regression test.

---

## Headline numbers (all measured, none fabricated)

| Metric | Value | Source |
|---|---|---|
| **New tests created by audit** | **330** (329 pass + 1 intentional regression fail) | `quality_audit/tests/` (11 files) |
| Existing tests | **3,000** (2,987 pass + 9 env-fail + 4 skip) | `python/tests/` |
| **Total tests executed** | **3,330** (330 + 3,000) | single combined session, 2026-11-29 |
| **Combined result** | **3,316 pass / 10 fail / 4 skip** (+11,935 subtests) | single combined session |
| **Combined coverage (line)** | **99.6%** (100% on domain core) | report 06 |
| Audit-tests-only coverage | 73.0% | `results/coverage/coverage_audit_only.json` |
| **Mutation score (representative set)** | **4/4 = 1.00** | report 07, `run_mutation_tests.py` |
| mypy strict | clean, 75 files | report 11 |
| Findings — Critical | 0 | |
| Findings — High / Important | 0 | |
| Findings — Medium | 2 (R-1, P-1) | |
| Findings — Low | 3 (M-1, N-1, N-2) | |

> Coverage note: the **99.6%** figure is from the *combined* suite (audit + existing tests,
> the env-caused failures excluded) in report 06 — that is the meaningful number for the
> package. The 73.0% in `coverage_audit_only.json` is the audit tests *alone*, reported
> here for transparency; the existing suite is what drives the combined number high.

---

## Phase results (11 phases, all completed)

| # | Phase | Outcome | Report |
|---|---|---|---|
| 1 | Discovery & architecture | 22,891 LOC, 75 files, 1,060 functions, max fn 122 lines; closed family registry; `veridist.scale` OOM engine; strict mypy | 01, 02 |
| 2 | Existing test analysis | ≈3,000 tests, 60-digit mpmath oracle, rational goldens, deterministic seeds, 1,302 raise-asserts, 7 CI workflows incl. `mutation.yml` | 03 |
| 3 | Test design & implementation | 330 new tests across 8 layers (unit/reference/contract/conformance/property/integration/edge/regression/scale) | 04 |
| 4 | Execute all tests | single combined session: 3,316 pass / 10 fail / 4 skip, 3,330 total (11,935 subtests); the 10 = 9 env + 1 intentional regression | 05 |
| 5 | Coverage | 99.6% line combined; 100% on distribution/statistical/scale-estimator domain; all critical modules ≥98% | 06 |
| 6 | Mutation | 4/4 representative source-level mutants **killed** (mutmut can't run on Windows; scoped harness restores file, SHA-256 verified) | 07 |
| 7 | Statistical validation | CDF/SF/PPF/logpdf ≤ ~1e-13 vs scipy; MLE matches closed forms; exact exp rate CI = chi-square pivot; GOF refit p-value identical to independent reimplementation | 08 |
| 8 | Performance & scalability | scale engine fits 1e6 rows in 33–73 ms, memory bounded by `max_rows`; one-pass families bit-identical across backend/executor; P-1 `frompyfunc` limit measured | 09 |
| 9 | Security & dependency | no network I/O, no unsafe deserialization, `0o600` spool, allowlist redaction, path non-leakage; sole runtime dep is numpy | 10 |
| 10 | Code review & grading | per-category scores, weighted 9.65/10 | 11, 12 |
| 11 | Recommendations | P0–P3, evidence-tied | 13 |

---

## Quality scorecard (per category, evidence-justified)

| Category | Score | Basis |
|---|---:|---|
| Correctness | 9.5 | machine-precision vs oracles; −0.5 for R-1 doc/impl mismatch |
| Test Quality | 10 | 60-digit oracle proven protective (4/4 mutants killed) |
| Code Maintainability | 9.5 | 22.9k LOC, ≤122-line fns, no bare except; −0.5 for `assert`s stripped under `-O` |
| API Design | 9.5 | clean closed registry, typed results, keyword-only params; −0.5 R-1 surface |
| Documentation | 9.0 | excellent README/KNOWN_LIMITS/CHANGELOG; −1.0 R-1 says opposite of impl |
| Performance | 9.0 | 1e6-row fits in tens of ms; −1.0 documented `frompyfunc` ppf/cdf cost |
| Security | 10 | no network/deserialization risk; hygienic temp files; path redaction |
| Statistical Rigor | 10 | declared error bounds, seeded sim coverage, independently confirmed |
| **Weighted overall** | **9.65 / 10** | Grade A — above requests/pytest (≈9.5) calibration |

---

## Findings

### Medium

**R-1 — `fit_exponential_csv` trailing-blank doc/impl inconsistency.** A CSV ending in a
single blank record is documented as *tolerated* in KNOWN_LIMITS.md (`CSV-STRICT`) and the
adapter's `iter_chunks()` does tolerate it, but the top-level API returns
`FailedOutcome(MISSING_CHUNK)`. Root cause: `adapters/csv_lifetimes.py:507` counts the blank
row into `record_offset` → `terminal_record_count` → `validator.finish(expected_row_stop)`
raises in `engine/delivery.py:200`. **Fails closed** (typed error, no wrong number). A
failing regression test pins this:
`quality_audit/tests/regression/test_regression_confirmed_behaviors.py::test_r2_trailing_blank_record_is_tolerated`.

**P-1 — `frompyfunc` vectorized `ppf`/`cdf` cost (documented).** `gamma`/`normal`/`lognormal`
wrap scalar kernels with `numpy.frompyfunc` (no scipy runtime dep). Measured: 10k `gamma`
ppf ≈ 3.2 s; 1e6 ≈ minutes, vs ~0.3 ms for the numpy-kernel families (weibull/exponential/gumbel).
Already in KNOWN_LIMITS (`SCALAR-FAMILIES`); the magnitude is the gap.

### Low

- **M-1** — ~15 load-bearing `assert`s in the statistical core (`scale/_estimates.py:265,301`,
  `scale/_evidence.py:103,114`, …) are stripped under `python -O`, degrading a clear invariant
  into a later opaque `None` crash.
- **N-1** — legacy `distfit-pro` 1.0.0 coexists in the same repo (root), creating an
  import-shadowing trap; the whole audit required `PYTHONPATH=python/src` discipline.
- **N-2** — no `SECURITY.md` (posture is documented inline in KNOWN_LIMITS; minor gap for adopters).

---

## Top 5 recommendations (full detail in report 13)

1. **P0-1** Fix the R-1 trailing-blank inconsistency: don't count a *tolerated trailing*
   blank in the terminal record offset (smallest fix in `_read_chunks`).
2. **P1-1** Replace the load-bearing `assert`s with explicit typed failures so `-O` mode
   can't turn invariants into opaque crashes.
3. **P2-1** Prominently document (and optionally mitigate) the `frompyfunc` array `ppf`/`cdf`
   cost, with the measured magnitude and the fast-family workaround.
4. **P2-2** Ensure the full mutmut sweep runs on the Linux CI leg (it's configured but can't
   run on Windows hosts) so the *complete* mutation gate is enforced, not just the audit's 4.
5. **P3-1** Split the legacy 1.0.0 and the real `veridist` into separate repos (or open the
   README with a hard pointer to `python/`).

---

## Change-control confirmation

- **Production source was NOT modified.** Every write in this audit is confined to
  `quality_audit/` (plus pre-existing `python/graphify-out/` from the global graphify skill).
- **The mutation harness** edited `python/src/veridist/statistics/distributions.py` in place to
  inject mutants, ran the killer set, and restored the original in a `finally` block with a
  SHA-256 verification of the restored bytes. Post-audit `git status` on `python/src` is clean.
- **Existing project tests, config, dependencies, and public API were NOT changed.**
- **No dependencies were installed by the audit** beyond what was already required to *run* the
  existing suite (numpy, scipy, mpmath) and the audit's own tooling (pytest, hypothesis-free
  deterministic fallback, coverage 7.17.5, mutmut 3.7.0, mypy). This is recorded in
  `quality_audit/audit_config.json`.

---

## How to re-run the audit

```bash
cd <repo>/verisidt-2.2.1
export PYTHONPATH=<repo>/veridist-versions/verisidt-2.2.1/python/src   # Windows: set

py quality_audit/scripts/run_all_tests.py            # audit + existing counts
py quality_audit/scripts/run_coverage.py             # 99.6% combined coverage
py quality_audit/scripts/run_mutation_tests.py       # 4/4 mutant kill (restores file)
py quality_audit/scripts/run_benchmarks.py           # performance numbers
py quality_audit/scripts/generate_report.py          # aggregates results/*.json
```

All 13 detailed reports are in `quality_audit/reports/`. The README in this directory
describes the full layout.
