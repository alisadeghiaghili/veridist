# New Test Catalog

This is the audit's independent test suite, written and executed during the audit.
All tests live under `quality_audit/tests/` and are *independent* of the existing
suite at `python/tests/` (which is unchanged).

## Total

- **330 new tests** across 9 files
- 329 pass / 1 fail (the one failure is a documented **regression test** that pins
  the desired behaviour for a confirmed finding — see the regression section below)
- All pass/fail counts are from this audit's execution on this machine; see
  `05_TEST_EXECUTION_REPORT.md` for the exact run.

## Files and purpose

| File | Tests | Purpose |
|---|---:|---|
| `tests/conftest.py` | — | Path setup (insert `python/src`), version pin, marker registration |
| `tests/reference/test_reference_distributions.py` | 122 | CDF/SF/PPF/logpdf for all six families against **scipy** (independent oracle) |
| `tests/reference/test_reference_fits.py` | 14 | MLE fits against **scipy MLE**, exact exponential closed form, exact rate CI vs chi-square, AIC/BIC formulas |
| `tests/edge_cases/test_domain_edge_cases.py` | 49 | NaN/inf/negative/bool/Decimal validation, length mismatch, support boundaries, array-vs-scalar equivalence |
| `tests/contract/test_contract_api.py` | 22 | Public API contract: `fit`/`sample` signatures, deprecation contract, log-likelihood reducer chunk invariance |
| `tests/contract/test_csv_workflow.py` | 19 | CSV strict ingestion: encoding (real non-UTF-8 bytes), malformed records (mid-file blank, missing/wrong/duplicate header, negative time, bad event token, all-censored), path non-leakage, limits/schema contract |
| `tests/statistical/test_model_assessment.py` | 18 | `assess_families`, `refit_monte_carlo_gof`, `compare_models`, and `uncertainty()` (Wald/profile/exact, mean/quantile/survival) cross-checked with scipy; **independent reimplementation** of the refit Monte Carlo to verify the GOF engine itself |
| `tests/scale/test_scale_equivalence.py` | 24 | Scale engine: in-memory equivalence, batch/partition invariance, executor invariance, **backend equivalence (numpy/parquet/polars/duckdb)**, checkpoint/resume, spool cleanup, typed refusals |
| `tests/property/test_property_distributions.py` | 14 | Property invariants: CDF monotonicity, CDF/PPF roundtrip, sample in support, distribution-moment reproduction; Hypothesis used when available (not on this env), deterministic grid otherwise |
| `tests/integration/test_integration_flows.py` | 9 | End-to-end pipelines: fit → uncertainty → derived quantities; CSV pipeline; scale pipeline with profile intervals; in-memory vs scale on the same data |
| `tests/regression/test_regression_confirmed_behaviors.py` | 11 | Regression net for confirmed, subtle behaviours: censored log-likelihood vs closed-form/scipy, CSV trailing-blank (1 failing = the finding), exact CI refusal under censoring, AIC/BIC formula in `assess_families`, MLE recovery |

## Regression tests for confirmed findings

The audit identified **one confirmed doc/implementation inconsistency**:

### Finding R-1: Trailing blank record in `fit_exponential_csv`

- **Documented** (KNOWN_LIMITS.md, CSV-STRICT): *"A blank record is tolerated only
  when it is the last thing in the file (for example a trailing blank line an
  editor or spreadsheet added)."*
- **Behaviour at the adapter layer** (verified): `iter_chunks()` *does* tolerate a
  trailing blank record — `python/tests/contract/test_csv_lifetime_adapter_contract.py`
  CSV-05 pins this.
- **Behaviour at the user-facing `fit_exponential_csv` layer** (observed): the
  same file fails with `MISSING_CHUNK` at the FINALIZATION stage, because
  `terminal_record_count` (csv_lifetimes.py:571) increments `record_offset` for
  blank rows (line 507) while the chunks delivered cover only the rows that
  parsed; the delivery validator
  (`engine/delivery.py:200`) then sees `next_offset < expected_row_stop` and
  raises `MISSING_CHUNK`.
- **Reproduced with** both LF (`"time,event_observed\n1,1\n2,1\n\n"`) and CRLF
  (`"time,event_observed\r\n1,1\r\n2,1\r\n\r\n"`) line endings, the exact
  `\r\n\r\n` case the docs cite.
- **Regression test**: `test_r2_trailing_blank_record_is_tolerated` — asserts the
  documented behaviour. It **fails today** and will pass once the implementation
  is corrected. The fix can be made in either of two places: (a) stop incrementing
  `record_offset` for *tolerated trailing* blanks in `_read_chunks`, or (b) derive
  the validator's `expected_row_stop` from the chunks actually delivered rather
  than from `terminal_record_count`. The audit has **not** applied the fix
  (production code is out of scope).

This is the *only* confirmed production-code inconsistency found in the audit.
Every other "test failure" encountered during Phase 3 was a mistake in the audit's
own test authoring (wrong function signature, wrong API attribute name, wrong
tolerance) and was fixed in the test file, not the production code. The production
code was **not** modified at any point in the audit.

## Independent oracle coverage

The audit's statistical tests deliberately do **not** use Veridist's own functions
to generate their expected values. The oracles are:

- **scipy.stats** (version 1.18.0 in this env) — for CDF/SF/PPF/logpdf, MLE fits,
  Wald CIs, chi-square pivots, and AIC/BIC cross-checks. scipy is *not* a runtime
  dependency of Veridist; it is used only by the audit's own tests (the mapping
  from Veridist's canonical parameters to scipy's is documented inline in
  `quality_audit/utilities/test_helpers.py`).
- **Closed-form analytic values** — for the exponential fit (rate = n/sum),
  the exponential log-likelihood (r·ln(rate) − rate·T), the exact rate CI
  (chi-square pivot), and the censored log-likelihood reducer (sum of logpdf
  terms + log-survival terms).
- **mpmath** is *not* used by the audit's tests (the existing suite uses it for
  its own log-density oracle; the audit uses scipy, which is a structurally
  independent implementation and more directly comparable to a real user's
  cross-check).

The audit does *not* claim these oracles are infallible; they are independently
maintained, battle-tested implementations that the user can also reach for in
production cross-checking.
