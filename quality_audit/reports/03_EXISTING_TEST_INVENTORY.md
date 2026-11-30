# 03 — Existing Test Inventory

**Location:** `python/tests/` · **3,000 tests collected** (2,952 `def test_*` + parameterized/unittest discovery) across 189 files.

## 1. Test style and conventions

The suite is **`unittest.TestCase`-dominated**: 2,945 indented `def test_*` methods, 464 `TestCase` subclasses, and only 7 plain pytest functions. This is consistent — the project predates a pytest-native style and the mutation/quality infrastructure is built around it. Notable conventions:

- **No `@pytest.mark.parametrize`.** Breadth is achieved by *explicit, named* test methods (e.g. `test_exp01_complete_sample_uses_independent_rational_golden`, `test_exp02_right_censoring_contributes_time_not_event`). Each case is individually addressable, which aids the mutation shard's test selection.
- **Strong numeric references.** Tolerance-based assertions use `math.isclose` / `assertAlmostEqual` (311 occurrences), often at `rel_tol=1e-15`, against *independently computed* golden values — e.g. exponential MLE tests compare `result.rate` to a rational `rational_rate(events, total_time)` and `result.log_likelihood` to a hand-derived closed form. They do **not** re-derive expectations from the implementation under test.
- **Independent high-precision oracle.** `tests/reference/log_density_oracle.py` reconstructs every binary64 input from its integer ratio and evaluates log-densities in **mpmath at 500+ digits** — a structurally independent check of the from-scratch `scipy`-free kernels (incomplete gamma, normal, gamma, lognormal, weibull, gumbel log-density).
- **Exception behaviour is heavily probed.** 1,302 `pytest.raises`/`assertRaises` — the typed error contracts (closed `code` enums, `VeridistError` hierarchy, support/probability validation) are explicitly tested.
- **Randomness is deterministic.** All Monte-Carlo / sampling tests take a caller-owned `numpy.random.Generator` seeded by the test (the documented `caller_owned_generator` policy). No unseeded `default_rng()`/`RandomState()` found.

## 2. Category inventory

| Category | Files | Test fns | What it covers | Quality assessment |
|----------|-------|----------|----------------|--------------------|
| `unit/` | 51 | 1,289 | Per-module behaviour, edge inputs, error paths | Broad; the largest category. Includes scale unit tests (`test_scale_fit`, `test_scale_duckdb`, `test_scale_polars`, …). |
| `contract/` | 49 | 859 | API contracts: signatures, return shapes, type-pair enforcement, error codes | Strong contract coverage of the public vocabulary. |
| `reference/` | 24 | 167 | **Independent numeric validation**: mpmath oracle for log-density; rational goldens for MLE; incomplete-gamma references | The most valuable category for a stats library. |
| `conformance/` | 2 | 36 | Unified-family-operation conformance (`test_unified_family_operations`, `test_v1_family_operations`) | Thin (2 files) — the distribution-operation contracts the mutmut config routes here. |
| `property/` | 12 | 81 | Scale invariance: chunk-size, executor, spool, checkpoint, multi-pass, source invariance | Hand-rolled property tests (no Hypothesis). |
| `statistical/` | 14 | 62 | Likelihood-scale, frame sweeps, statistical behaviour | |
| `scale/` | 7 | 115 | Scale-engine evidence tests + structure | Includes the 3 evidence runners. |
| `quality/` | 24 | 288 | **The gates themselves**: coverage gate, mutation evidence, ADR index, scale-evidence workflow, reproducibility metadata | Meta-tests that enforce the quality bar. |
| `docs/` | 4 | 53 | Documentation examples render / run | |
| `browser/` | 2 | 2 | Playwright UI tests | **Out of scope** — requires `playwright` (not installed); excluded from execution. |

## 3. Strengths (evidence-based)

1. **Independent references, not self-referential.** MLE tests compare against closed-form rational values; log-density against a 500-digit mpmath oracle. This is the single most important property for a statistics library and it is present.
2. **Exception contract coverage** is extensive (1,302 raise-assertions) — typed failures with closed codes are validated, including the "no data value in a message" redaction contract.
3. **Deterministic randomness** — Monte-Carlo and sampling are reproducible (caller-owned seeded generators), so no flaky statistical tests.
4. **Self-defending infrastructure** — `conftest.py` watchdog prevents a hung buffer from masquerading as a pass; `process_isolation` keeps thread-pool libraries out of forked mutation children; `quality/` meta-tests enforce the coverage (95/98/90) and mutation (≥0.8) floors with *reject-the-fake-evidence* tests (e.g. `test_rejects_global_line_or_branch_failure`).
5. **No weak-assertion smell**: 0 bare-`pass` test bodies, 0 truthy-only `assert x`, 0 `assertEqual(True, …)`.

## 4. Weaknesses and gaps (where new tests add value)

These are not "the existing tests are bad" — they are *independent, additive* gaps this audit fills:

1. **No second, structurally independent oracle for CDF/quantile/interval values.** The mpmath oracle covers **log-density** only. `cdf`, `sf`, `ppf`, the fit MLEs for the 5 non-exponential families, and `uncertainty()` intervals (Wald/profile/exact chi-square) are checked mostly against the implementation's own closed forms or its own sampling. **scipy** (a fully independent, battle-tested implementation) is available in the environment and is *not* used by the existing suite as a cross-check. This audit adds scipy-oracle reference tests for CDF/SF/PPF, per-family MLE, AIC/BIC, and the exact exponential chi-square interval.
2. **`@pytest.mark.parametrize` is unused.** Matrix-style edge sweeps (extreme parameter values, support boundaries, array↔scalar equivalence across many shapes) are written as repeated methods. The audit contributes parametrized sweep tests for the array broadcasting contract and extreme-value tails.
3. **Hypothesis is unused** (0 imports). Randomized *property* tests of distribution invariants (CDF monotonicity, cdf+sf=1, quantile/CDF round-trip) over generated inputs are absent; the existing property tests are hand-rolled for the scale engine. The audit adds deterministic property tests (and documents where Hypothesis would be ideal).
4. **Thin categories relative to complexity:** `conformance/` (2 files) and the strict-CSV adapter (`adapters/csv_lifetimes.py` referenced by only 8 test files) are the thinnest relative to their surface. The audit adds CSV-workflow edge tests (encoding, blank-record rules, malformed numerics, column mismatch, empty files).
5. **Scale-engine interruption/failure paths** are partly covered by the invariance property tests, but *interrupted-run → resume* equivalence and *temp-file cleanup after a forced failure* are harder to probe; the audit adds targeted checkpoint-resume and spool-cleanup tests.
6. **Performance evidence** is CI-only (the scale-evidence runners) and not part of the local test run; the audit adds a controlled, bounded performance benchmark with explicit conditions.

## 5. Mapping existing tests → modules (gaps flagged)

| Module | Existing test strength | Gap to fill |
|--------|------------------------|-------------|
| `statistics/distributions` | mpmath log-density oracle; vectorized probes | scipy CDF/SF/PPF cross-check; array↔scalar equivalence sweep; tail extreme values |
| `families/*` (fits) | rational MLE (exponential), convergence | scipy MLE for normal/gamma/weibull/lognormal/gumbel; censoring-likelihood |
| `families/uncertainty` | 66 referencing files; interval tests | scipy exact chi-square; Wald analytic; profile coverage; unbounded flags |
| `inference` | 61 files | AIC/BIC closed-form; p-value calibration on a known grid; refusal paths |
| `execution` (CSV) | 68 files | strict-CSV edge cases; checkpoint create/resume/SHA-mismatch |
| `adapters/csv_lifetimes` | **8 files (thin)** | encoding/blank-record/malformed-numeric/column rules |
| `scale` (engine) | 141 files; invariance properties | backend equivalence (numpy/parquet/polars/duckdb); spool cleanup; interrupt-resume |
| `domain` | 29+ files | Decimal/bool/nan/inf/negative validation; array length mismatch |
| `engine/provenance` | high | serialization round-trip; digest stability |
| `engine/delivery` | high (guarded) | bound enforcement under load |
| `reporting/exponential` | **low (thin)** | output format |

## 6. Verdict

The existing suite is **strong by any standard** — independent numeric references, extensive exception-contract coverage, deterministic randomness, and self-enforcing quality gates. The realistic gaps are *additive*, not corrective: a second independent oracle (scipy) for the non-log-density numerics, parametrized edge sweeps, the thin CSV/reporting surfaces, and scale backend/interruption equivalence. **This audit's new tests are designed to fill exactly those gaps without duplicating the strong existing coverage, and to never assume an unsupported feature exists** (per `KNOWN_LIMITS.md`).

*Execution results for the existing suite are in `reports/05_TEST_EXECUTION_REPORT.md`.*
