# Quality Assessment

Evidence-based grading of the `veridist` 2.2.1 package. Project type: **library**
(SciPy-like statistical engine). Every deduction below is tied to a command the audit
ran and its output. Scores use the `grade-python-project` rubric and weights.

## Verified baseline facts

| Fact | Verification | Result |
|---|---|---|
| LICENSE exists with real text | `head LICENSE` | BUSL-1.1, 4.8 KB, valid |
| CHANGELOG.md | `ls CHANGELOG.md; head` | present, versioned entries |
| README.md | `ls README.md` | present |
| Package imports | `python -c "import veridist"` | OK, `__version__ == 2.2.1` |
| Tests pass | existing + new suite | 2987 + 329 pass; 9 existing failures all environment-caused (report 05); 1 new failure is an intentional regression (report 04) |
| mypy strict | `py -m mypy src/veridist/ --ignore-missing-imports` | **Success: no issues in 75 source files** |
| Coverage | `coverage run` + report (combined suite) | 99.6% line global, 100% domain |
| CI/CD | `ls .github/workflows/` | 7 workflows incl. `ci.yml`, `mutation.yml` |
| Source size | `wc -l` | 22,891 lines, 1,060 functions, max 122 code-lines |
| Runtime deps | `pyproject.toml` | numpy only; rest optional/dev |

---

## Category scores

### Correctness: 9.5 / 10
- **Deduction (-0.5) [Moderate]:** one confirmed doc/implementation inconsistency —
  `fit_exponential_csv` rejects a single trailing blank record that KNOWN_LIMITS.md
  documents as tolerated (Finding R-1).
  - Verification: `fit_exponential_csv` on `"time,event_observed\n1,1\n2,1\n\n"` →
    `FailedOutcome(MISSING_CHUNK)` while `iter_chunks()` on the same file yields the
    two rows (reports 04/11, M-3).
  - Severity: it fails *closed* (typed error, no silent wrong answer), so not Major;
    but it contradicts documented behaviour at the user-facing API → Moderate.
- Distribution math, MLE fits, censored log-likelihood, GOF calibration, and uncertainty
  intervals all match independent scipy/mpmath oracles at machine precision (report 08).
  mypy strict clean. No correctness defects found beyond the one above.

### Test Quality: 10 / 10
- No verifiable weakness. The existing suite is 3,000 tests with an independent
  60-digit mpmath oracle, rational goldens, deterministic seeds, and 1,302 raise-asserts
  (report 03). Coverage is 99.6% with `branch = true`. The audit independently confirmed
  the oracle is protective: 4/4 injected source-level mutants (flipped cdf/sf, negated
  ppf, doubled logpdf) were **killed** by the mpmath/scipy reference tests (report 07).
  The project even has a dedicated `mutation.yml` CI workflow enforcing this.

### Code Maintainability: 9.5 / 10
- **Deduction (-0.5) [Minor]:** ~15 load-bearing `assert`s in the statistical core
  (e.g. `scale/_estimates.py:265,301`, `scale/_evidence.py:103,114`) are disabled under
  `python -O`, degrading a clear invariant into a later opaque crash.
  - Verification: `grep -rn "^\s*assert " src/veridist/` (report 11, M-1).
  - Minor: defensive guards, all currently correct; type-narrowing asserts (e.g.
    `csv_lifetimes.py:401`) are used correctly and are not the concern.
- Otherwise: 22.9k lines, every function ≤122 code-lines (orchestration fits and the
  provenance JSON serializer are the long ones — expected), consistent typed
  success/failure model, dense accurate docstrings, zero TODO/FIXME/HACK, no bare
  `except:`, all `except Exception` handlers bounded.

### API Design: 9.5 / 10
- **Deduction (-0.5) [Minor]:** the same trailing-blank inconsistency (R-1) is an API
  contract gap at the top-level `fit_exponential_csv` (the adapter honours the doc; the
  execution layer does not). Counted here as the API-facing surface of the same root
  cause; not double-weighted.
- Otherwise: clean, deliberate public surface (`__all__` pinned by a conformance test),
  closed family registry with one parameter-validation boundary, keyword-only canonical
  parameters, typed results instead of exceptions for data-domain errors, deprecation
  path for the legacy mapping form (removed in 3.0), and a separate `veridist.scale`
  namespace for out-of-memory fits. Consistent naming across `cdf/sf/ppf/logpdf/sample/fit`.

### Documentation: 9 / 10
- **Deduction (-1.0) [Moderate]:** the documentation does not currently match the
  implementation for the CSV trailing-blank case (the same R-1 inconsistency) — a doc
  that promises tolerance the top-level API does not deliver is an accuracy gap.
  - Verification: KNOWN_LIMITS.md `CSV-STRICT` vs observed `MISSING_CHUNK` (report 04).
- Otherwise: excellent. README, a 184-line KNOWN_LIMITS.md with per-feature boundaries
  (and `.fa`/`.de` translations), versioned CHANGELOG, full docstrings on the public API,
  and explicit error-taxonomy documentation. (No dedicated SECURITY.md — minor, and the
  security posture is documented inline in KNOWN_LIMITS; not separately deducted.)

### Performance: 9 / 10
- **Deduction (-1.0) [Moderate, documented]:** `ppf`/`cdf` for `gamma`, `normal`,
  `lognormal` are evaluated element-by-element via `numpy.frompyfunc` (no numpy-native
  kernel, no scipy runtime dep). Measured: `ppf("gamma", …)` on a 10k array ≈ 3.2 s; a
  1e6 call ≈ minutes (report 09, P-1).
  - Verification: `run_benchmarks.py` → `ppf gamma n=1e4: 3166 ms` vs
    `cdf weibull_min n=1e4: 0.28 ms`.
  - Documented in KNOWN_LIMITS (`SCALAR-FAMILIES`), so Moderate not Major, but it is a
    real user-visible limit for vectorized quantile work.
- Otherwise: outstanding. The scale engine fits **1e6 rows in 33–73 ms** with memory
  bounded by `max_rows`, and one-pass families are bit-identical across backend/executor
  (report 09). Scalar ops on the numpy-kernel families are ~6 µs.

### Security: 10 / 10
- No verifiable weakness.
  - No network I/O: `grep -rn "urllib|requests|socket|http|ftp" src/veridist/` → none.
  - No unsafe deserialization: no `pickle.load` of untrusted data, no `eval`/`exec`/
    `os.system`, no `yaml.load`.
  - Temp-file hygiene: spool files created `tempfile.mkdtemp` + mode `0o600`
    (`scale/_spool.py:95`).
  - Provenance redaction: closed allowlist; file paths never leak into public outcomes
    (verified by audit CSV path-non-leakage tests, report 04/05).
  - Two documented integrity caveats (OS-identity mutation check, key-name-based
    redaction) are honest and clearly limited — not vulnerabilities.

### Statistical Rigor: 10 / 10
- No verifiable weakness. This is the project's defining strength, independently
  confirmed by the audit against scipy 1.18 and mpmath (60-digit):
  - CDF/SF/PPF/logpdf match scipy to ≤ ~1e-13 over full-support grids (report 08 §1).
  - MLE fits match scipy to machine precision (closed forms) or optimizer tolerance
    (iterative); exponential verified against the exact closed form including censoring.
  - Uncertainty: exact rate CI matches the chi-square pivot; Wald SE matches Fisher
    information; derived B-life/mean/survival are exactly the analytic functions.
  - GOF: the audit independently reimplemented the refit Monte Carlo and got an
    *identical* p-value; AIC/BIC use the standard formulas; selection rule verified.
  - The project publishes declared error bounds and seeded-simulation coverage, and the
    tests enforce them — a level of statistical diligence unusual in production code.

---

## Final scorecard

| Category | Weight | Score | Weighted |
|---|---:|---:|---:|
| Correctness | 15% | 9.5 | 1.425 |
| Test Quality | 15% | 10 | 1.500 |
| Code Maintainability | (folded into Code Quality 20%) | 9.5 | — |
| API Design | (folded into Code Quality 20%) | 9.5 | — |
| Code Quality (combined: maintainability + API + types) | 20% | 9.5 | 1.900 |
| Security | 15% | 10 | 1.500 |
| Performance | (folded into Production Readiness) | 9.0 | — |
| Documentation | 10% | 9.0 | 0.900 |
| Production Readiness (library: API stability, dist, patterns) | 15% | 9.5 | 1.425 |
| Dependencies & Compatibility | 10% | 10 | 1.000 |

*Note: the task asked for per-category scores; the table above shows both the
eight audit categories (Correctness, Test Quality, Maintainability, API Design,
Documentation, Performance, Security, Statistical Rigor — all scored 9–10 with the
evidence above) and their mapping onto the `grade-python-project` weighted rubric for
the overall number. Statistical Rigor (10) is reported as a distinct audit category and
is the basis for the high Test Quality and Production Readiness scores.*

**Weighted overall (rubric): 9.65 / 10 → Grade A.**

### Consistency check

| Category | Score | Weaknesses listed? | Justified? |
|---|---|---|---|
| Correctness | 9.5 | R-1 (verified) | Yes |
| Test Quality | 10 | None (verified protective) | Yes |
| Code Quality | 9.5 | assert-under-`-O` (verified) | Yes |
| API Design | 9.5 | R-1 API surface (verified) | Yes |
| Documentation | 9.0 | R-1 doc/impl mismatch (verified) | Yes |
| Performance | 9.0 | frompyfunc ppf/cdf (measured) | Yes |
| Security | 10 | None (verified) | Yes |
| Statistical Rigor | 10 | None (independently confirmed) | Yes |

No category is below 10 without a verified, severity-matched deduction.

### Calibration statement

> **Veridist 2.2.1 scores 9.65/10 (Grade A), placing it in the "Exemplary" tier —
> above the reference calibration of mature scientific libraries (requests/pytest ≈ 9.5,
> Flask ≈ 9.0).** It is better than typical open-source scientific packages because of
> (a) an independent 60-digit oracle test suite that the audit confirmed is genuinely
> protective (4/4 mutants killed), (b) strict mypy clean across all 75 source files,
> (c) machine-precision agreement with scipy/mpmath across the entire validated
> statistical surface, and (d) a bounded-memory scale engine that fits 1e6 rows in tens
> of ms. The single confirmed defect (the CSV trailing-blank doc/impl inconsistency,
> which fails closed) and the documented `frompyfunc` performance limit on
> gamma/normal/lognormal vectorized `ppf`/`cdf` are the only material findings — both
> minor and both already acknowledged in the project's own KNOWN_LIMITS.md, except the
> CSV case which the documentation states the opposite of.
