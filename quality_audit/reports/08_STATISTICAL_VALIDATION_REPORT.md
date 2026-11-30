# Statistical Validation Report

This is the audit's most important section. The principle: **never let the
implementation grade itself.** Every expected value used by the audit's statistical
tests comes from an *independent* reference — scipy.stats (a structurally independent
implementation) or closed-form analytic values — never from Veridist's own functions.
The parameter mappings (Veridist canonical names → scipy kwargs) are documented inline
in `quality_audit/utilities/test_helpers.py` so the reference is itself auditable.

## 1. Distribution functions: Veridist vs scipy (measured over grids)

Measured as the maximum error over a 200-point grid of the support per family, against
scipy 1.18.0:

| family | op | max relative error | max absolute error |
|---|---|---:|---:|
| normal | cdf | 8.8e-15 | 1.1e-16 |
| normal | sf | 9.4e-15 | 1.1e-16 |
| normal | logpdf | 0 (bit-exact) | 0 |
| normal | ppf | 8.6e-15 | 3.2e-14 |
| gamma | cdf | 1.0e-15 | 7.8e-16 |
| gamma | sf | 3.2e-15 | 7.8e-16 |
| gamma | logpdf | 2.2e-16 | 8.9e-16 |
| gamma | ppf | 8.4e-16 | 3.6e-15 |
| weibull_min | cdf | 3.9e-16 | 5.6e-17 |
| weibull_min | sf | 0 (bit-exact) | 0 |
| weibull_min | logpdf | 5.4e-16 | 7.1e-15 |
| weibull_min | ppf | 2.2e-16 | 2.2e-16 |
| lognormal | cdf | 9.1e-14 | 2.2e-16 |
| lognormal | sf | 3.1e-15 | 2.2e-16 |
| lognormal | logpdf | 6.4e-16 | 3.6e-15 |
| lognormal | ppf | 2.6e-14 | 6.8e-13 |
| gumbel_right | cdf | 0 (bit-exact) | 0 |
| gumbel_right | sf | 3.8e-16 | 1.1e-16 |
| gumbel_right | logpdf | 2.2e-16 | 2.2e-16 |
| gumbel_right | ppf | 0 (bit-exact) | 0 |
| exponential | cdf | 3.1e-16 | 1.1e-16 |
| exponential | sf | 1.1e-15 | 1.1e-16 |
| exponential | logpdf | 2.5e-16 | 1.8e-15 |
| exponential | ppf | 3.4e-16 | 8.9e-16 |

**Interpretation.** All distribution-function values agree with scipy at or near
machine epsilon (≤ ~1e-13 relative across the full grid including the tails). Several
operations are bit-exact (weibull/gumbel use numpy-native kernels that match scipy
exactly; logpdf normal is exact). The largest errors (lognormal ppf, ~1e-14 relative)
are still 11 orders of magnitude inside any practical tolerance. There is no evidence
of a numerical error in the CDF/SF/PPF/logpdf implementations on the validated grids.

## 2. CDF/PPF round-trip and CDF+SF=1

- `cdf(family, ppf(family, q)) == q` verified for all six families at q ∈
  {0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999} (max error ≤ 1e-8, all pass).
- `cdf(x) + sf(x) == 1` verified at interior points for all six families (max error
  ≤ 1e-12, all pass).
- The project's own mpmath (60-digit) oracle (`test_unified_distribution_reference.py`)
  additionally pins `cdf`/`sf` against `erfc`/incomplete-gamma at 1e-12 — and the
  audit's mutation test (report 07) confirms a flipped cdf/sf is killed by it.

## 3. Maximum-likelihood fits: Veridist vs scipy MLE

Measured as the maximum parameter error over n=1000 samples, 5 seeds per family,
Veridist `fit` vs scipy `.fit()` on the identical data:

| family | max relative parameter error |
|---|---:|
| normal | 2.2e-16 (essentially exact — closed form) |
| lognormal | 3.8e-16 (exact on the log transform) |
| exponential | 2.3e-16 (closed form rate = n/sum) |
| gumbel_right | 1.5e-8 (location-scale, converged) |
| gamma | 3.7e-8 (converged) |
| weibull_min | 1.9e-5 (converged, most ill-conditioned) |

**Interpretation.** The one-parameter and closed-form families (exponential, and the
normal/lognormal/gumbel location-scale MLEs) agree with scipy to machine precision.
The iterative MLEs (gamma, weibull_min) agree to ~1e-8..1e-5 — the difference is pure
optimizer tolerance between two independent Newton/root-finders, not a statistical
error. The exponential fit is verified **exactly** against the closed form
`rate = events / total_time` (including the censored case `rate = events / total_time_on_test`)
and the closed-form log-likelihood `r·ln(rate) − rate·T`.

## 4. Censored log-likelihood reducer

Verified against both a closed form and scipy's elementwise `logpdf` + `logsf`:

- Exponential, censored: `sum(logpdf(events)) + sum(logsf(censored))` — exact (0.0 diff).
- Normal, censored: matches scipy `logpdf`/`logsf` to ≤ 1e-14 relative.
- Weibull, censored: matches scipy to ≤ 1e-10 relative.

This is the censored path's core numerical contract; it is held by the regression
tests (report 04) with an independent scipy oracle.

## 5. Uncertainty intervals

- **Exact exponential rate CI** (`method="exact"`): matches the chi-square pivot
  `rate ∈ [χ²(p_lo, 2r)/(2T), χ²(p_hi, 2r)/(2T)]` (scipy) to ≤ 1e-7 relative.
- **Wald SE for exponential rate**: matches `rate / sqrt(events)` (Fisher information)
  to ≤ 1e-8.
- **Wald 95% CI for normal mu**: matches `mu ± 1.96·sigma/sqrt(n)` (scipy z) to ≤ 1e-6.
- **Profile vs Wald** for the exponential rate at n=250: agree to ≤ 5% relative (as
  expected for a well-behaved likelihood).
- **Derived quantities** (mean, B10 quantile, survival): point estimates are exactly
  the analytic functions of the fitted rate (`1/rate`, `−ln(0.9)/rate`, `e^{−rate·t}`)
  and the intervals bracket them.
- Refusal contract: `method="exact"` raises `ValueError` under right censoring (the
  chi-square pivot does not apply) — verified.

The KNOWN_LIMITS doc reports seeded-simulation coverage of 95% intervals between ~92%
and ~96% on its declared grid; the audit independently confirmed the *formulas* are
correct, which is the prerequisite for that coverage claim.

## 6. Model assessment (GOF, AIC/BIC, selection)

- **Refit Monte Carlo GOF p-value**: the audit *independently reimplemented* the
  exponential KS refit (draw from the fitted model, refit by closed form, KS) with the
  same RNG seed and compared to Veridist's `refit_monte_carlo_gof` — the p-values are
  **identical** (0.0 difference). The Monte Carlo standard error matches
  `sqrt(p(1−p)/n)` exactly.
- **Calibration sanity**: fitting exponential data and testing with exponential GOF
  yields a KS p-value comfortably above the 0.01 adequacy floor (the null is true, so
  the test is not anti-calibrated).
- **AIC/BIC in `assess_families`**: for every assessed family, `AIC == −2·lnL + 2k` and
  `BIC == −2·lnL + k·ln(n)` (standard formulas) to ≤ 1e-12 — pinned by a regression test.
- **Selection rule**: `compare_models` returns the lowest-AIC family among those with
  `p_value ≥ threshold`, else `NONE_ADEQUATE` — verified against constructed candidates.

## 7. Scale-engine statistical equivalence

- One-pass families (normal, exponential): scale fit is **bit-identical** to the
  in-memory fit (exact sufficient-statistic estimators) and the canonical state
  digest is identical across batch size, partition layout, executor, and backend
  (numpy/parquet/polars/duckdb all produce the same digest).
- Multi-pass families (gamma, weibull, gumbel): scale and in-memory fits agree to
  ≤ ~1e-7 relative (both converge to the same MLE; the difference is summation order
  between engines). This is within the optimizer tolerance and is the documented
  "agreement within rounding error" behaviour.

## Bottom line

Across distribution functions, MLE fits, censored log-likelihood, uncertainty
intervals, GOF calibration, and the scale engine, Veridist 2.2.1 matches independent
reference implementations (scipy, mpmath, closed forms) at or near machine precision
for the exact families and to optimizer tolerance for the iterative ones. **The audit
found no statistical inaccuracy in the validated surface.** The one confirmed
inconsistency (trailing blank record in `fit_exponential_csv`) is a *workflow/engine*
bug, not a statistical one (report 04, Finding R-1).
