# 01 — Architecture Report

**Package:** `veridist` 2.2.1  ·  **Source root:** `python/src/veridist`  ·  **Commit:** `8d6a3b7`  ·  **Branch:** `version-2.2.1`

## 1. Scope and the legacy twin

The repository contains **two unrelated Python projects**:

| Path | Project | Version | Status in this audit |
|------|---------|---------|----------------------|
| `python/src/veridist/` | **Veridist** (lifetime data analysis) | 2.2.1 | **IN SCOPE — the audited package** |
| `distfit_pro/`, root `pyproject.toml`, root `tests/` | `distfit-pro` (25-distribution fitting) | 1.0.0 | **OUT OF SCOPE — legacy** |

The root `pyproject.toml` (`name = "distfit-pro"`, `requires-python >=3.8`, scipy/pandas/matplotlib deps) does **not** configure Veridist. The real package config is `python/pyproject.toml` (`name = "veridist"`, `requires-python >=3.11`, single hard dep `numpy>=1.26,<3`). The legacy project is even installed in the audit environment as `distfit-pro 1.0.0`, and a stale `veridist 1.0.1` exists in system site-packages (see §6) — both are deliberately shadowed.

## 2. Design philosophy

Veridist is built around three documented pillars (from `python/src/veridist/__init__.py` docstring and `KNOWN_LIMITS.md`):

1. **Evidence-first fitting.** Fits return typed `FitSuccess`/`FitFailure` outcomes; uncertainty is computed lazily and is a value, never an exception. Reproducibility is a first-class contract: within one numeric environment, a scale fit is *bit-identical* for every batch size, partition layout, executor, worker count, spool and resume point.
2. **Explicit execution contracts.** The top-level API uses a small, closed vocabulary of typed observation objects (`ExactLifetime`, `RightCensoredLifetime`, `ExactValue`, `RightCensoredValue`). Error handling is a typed hierarchy rooted at `VeridistError` with closed `code` enums.
3. **Bounded-memory scalability.** `veridist.scale` fits the six families to data that does not fit in memory by reading in batches and accumulating *exact, mergeable statistics* (not approximate moments), so results do not depend on chunking.

`numpy` is loaded lazily on first array operation; the package's import surface otherwise needs only the standard library.

## 3. Layered architecture

```
                      veridist (public API: fit, cdf/sf/ppf/logpdf/sample, CSV entry points)
   ┌───────────────────────────────────────────────────────────────────────────────────────┐
   │ inference.py   assess_families · refit_monte_carlo_gof · compare_models · AIC/BIC      │  model selection & GOF (in-memory, uncensored only)
   │ execution.py   fit_exponential_csv / _checkpointed_* · create_checkpointed_csv_store   │  durable CSV path (rate-only exponential)
   ├───────────────────────────────────────────────────────────────────────────────────────┤
   │ families/      dispatch.fit · registry · results (FitSuccess/Failure) · uncertainty    │  per-family MLE + uncertainty
   │ statistics/    distributions (scalar+vectorized kernels) · log_density · log_likelihood │  numeric core: the verified math
   │ scale/         fit / sources / executors / checkpoints / spool / profile / gof         │  out-of-memory engine (exact states)
   ├───────────────────────────────────────────────────────────────────────────────────────┤
   │ domain/        lifetimes · values · arrays · _numeric                                  │  typed observations & validation
   │ engine/        provenance · checkpoint · delivery · streaming · outcome · errors       │  execution/provenance infrastructure
   │ adapters/      csv_lifetimes (strict UTF-8 time,event_observed)                        │  file ingestion
   │ reporting/     exponential report                                                      │  output formatting
   └───────────────────────────────────────────────────────────────────────────────────────┘
```

### Responsibility of each layer
- **`statistics/`** — the numerical core. `distributions.py` implements all six families' `logpdf/cdf/sf/ppf/sample` as a dispatch over immutable kernel tables (`_CDF`, `_SF`, `_PPF`, `_SAMPLE`) with both numpy-native and scalar-wrapped paths. The hardest math lives here: a from-scratch regularized incomplete-gamma (power series + modified Lentz continued fraction, deviance-form prefactor to avoid `shape·log(shape)` cancellation), Acklam's inverse-normal with Newton refinement, multiplicative bisection for the gamma quantile, and `log1p`/`expm1`-based stable tails. **No scipy runtime dependency** — these are the verified, mutation-guarded kernels.
- **`families/`** — one MLE per family (`fit_normal`, `fit_gamma`, `fit_weibull`, `fit_lognormal`, `fit_gumbel_right`, `fit_exponential`) plus the shared `uncertainty.py` (observed-information covariance, Wald/profile/exact intervals, derived mean/quantile/survival via delta method with Richardson-extrapolated gradients) and `_models.py` (analytic Hessians). `dispatch.fit` is the single user-facing fitter; `registry.py` is the closed, immutable family/parameter/support contract that the operation tables are validated against at import time.
- **`inference.py`** — model assessment: `refit_monte_carlo_gof` (KS/AD/CvM with caller-owned `numpy.random.Generator`), `assess_families` (adequacy-gated AIC selection), `compare_models`, `information_criteria`, `summarize_calibration`. Strictly in-memory, uncensored, finite; refuses scale sources and >100k rows (`RefitGofRefused`).
- **`scale/`** — the out-of-memory engine (largest module, ~9.4k lines, all private `_*.py`). A *state* is an immutable value summarizing a multiset of observations (exact integer sums in "units"); a *source* yields batches; an *executor* runs partition tasks serially/threaded/process; multi-pass families (`weibull_min`, `gumbel_right`) re-read via a *planner* + *pilot* + *spool*; a *partition store* (SQLite) checkpoints for resume; `_profile_intervals`/`_gof` add inference. Sources: `NumpySource`, `ParquetSource`, `ArrowSource`, `PolarsSource`, `DuckDBSource`.
- **`engine/`** — infrastructure shared by the CSV path and the scale engine: `provenance.py` (1.2k lines of closed, serializable provenance records — partitions, row counts, passes, digests, numeric environment), `checkpoint.py`, `delivery.py` (`BoundedChunkBuffer` with the test-guarded condition variable), `streaming.py`, `outcome.py`, `errors.py` (the `VeridistError` taxonomy).
- **`domain/`** — the typed observation layer and `arrays.py` (`lifetimes_from_arrays`, `values_from_arrays`) which build observations from columns.
- **`adapters/csv_lifetimes.py`** — the strict CSV reader (UTF-8, exactly `time,event_observed`, `1`=event/`0`=right-censored; blank records rejected except a single trailing one).

## 4. The six families and their contracts

| Family | Support | Canonical params (role) | Aliases | Notes |
|--------|---------|--------------------------|---------|-------|
| `normal` | all real | `mu` (finite), `sigma` (>0) | `gaussian` | Acklam ppf; native normal sampler |
| `gamma` | (0,∞) | `shape` (>0), `scale` (>0) | — | bisection ppf; incomplete-gamma core |
| `weibull_min` | (0,∞) | `shape` (>0), `scale` (>0) | `weibull` | zero-located; multi-pass at scale; `fixed_shape` option |
| `lognormal` | (0,∞) | `mu_log` (finite), `sigma_log` (>0) | — | wraps scalar kernels element-wise |
| `gumbel_right` | all real | `location` (finite), `scale` (>0) | `gumbel` | right Gumbel (max-value); multi-pass at scale |
| `exponential` | [0,∞) | `rate` (>0) | — | zero-located; rate-only; closed-form MLE `r = events/total_time` |

Parameter validation is uniform: `ParameterSpec.validate` rejects non-real/bool, non-finite, and (for POSITIVE role) non-positive values. The operation tables are validated at import (`_verify_operation_tables`) so a missing or extra kernel fails fast.

## 5. Public API surface (from `__all__`)

- **Top level** (`veridist`): `fit`, per-family fitters, `cdf/sf/ppf/logpdf/sample`, `lifetimes_from_arrays/values_from_arrays`, observation types, the strict-CSV exponential entry points, the log-likelihood chunk reducers, and the error classes.
- **`veridist.scale`** (separate namespace, *not* exported at top level): `fit`, `profile_intervals`, `large_n_gof`, `mean/quantile/survival`, the five source classes, `ThreadExecutor`/`ProcessExecutor`, `ScaleSpoolPolicy`, `SQLitePartitionStore`, and the provenance + error types.
- **`veridist.inference`**: `assess_families`, `refit_monte_carlo_gof`, `compare_models`, `information_criteria`, `summarize_calibration` and their result dataclasses.

## 6. Build / test / quality tooling

- **Config:** `python/pyproject.toml` — pytest `testpaths=["tests"]`, coverage `source=["veridist"]` branch=true, mypy `strict` over `src`, ruff `E,F,I,UP`, mutmut config binding the critical scope.
- **Quality gates (self-testing infrastructure in `python/tests/quality/` + `python/tools/`):**
  - `tools/check_coverage.py` enforces a **deterministic coverage gate**: global line & branch ≥ 95%, critical modules (domain/statistics/families/engine/scale) ≥ 98%, per-file ≥ 90%, against expected denominators and a zero-exception pragma budget in `quality/coverage-manifest.json`.
  - `tools/run_mutation.py` + `quality/mutation-manifest.json`: **fail-closed mutation** in 8 shards, minimum score **0.8 per critical module**, pinned mutmut 3.7.0.
  - Scale-evidence runners/checkers (`run_scale_engine_evidence.py` etc.) validate candidate-bound throughput/memory measurements (Linux up to 1e9 rows).
- **CI (`.github/workflows/`):** `veridist-release.yml` (reproducible build + wheel smoke test), `scale-evidence.yml` (cross-platform scale measurement, requires the gate+mutation checks green), `mutation.yml` (8 shards, Python 3.13), and the legacy `ci.yml`/`v1-*.yml` for `distfit-pro`.

## 7. Dependencies

| Dependency | Constraint | Required for |
|-----------|-----------|--------------|
| `numpy` | `>=1.26,<3` | **core** (only hard dep) |
| `pyarrow` | `>=16.1` | `veridist[arrow]` — Parquet/Arrow sources, scale |
| `polars` | `>=1.37.0` | `veridist[polars]` — Polars source |
| `duckdb` | `>=1.5.0` | `veridist[duckdb]` — DuckDB source |
| `mpmath` | `==1.3.0` | test-only — high-precision oracle in `tests/reference` |
| `pytest`, `pytest-cov`, `coverage`, `PyYAML` | test extras | testing |
| `mutmut` | `==3.7.0` | mutation extra |
| `mypy`, `ruff` | lint extras | static analysis |

Optional data libraries are imported lazily (never at package import); a missing extra is a typed `ScaleSourceError(OPTIONAL_DEPENDENCY_MISSING)`, not an `ImportError`.

## 8. Notable architecture properties verified

- **Closed registries validated at import**: the distribution kernel tables, fit fitters and the family registry cross-check each other; an inconsistency raises `RuntimeError` at import, so a half-wired family cannot ship silently.
- **Lazy, optional imports** of pyarrow/polars/duckdb keep the core import surface tiny and dependency-light.
- **Immutability throughout**: `MappingProxyType` tables, frozen slot dataclasses, `FamilyRegistry` with a sealing `__setattr__`.
- **Provenance as values**: `engine/provenance.py` models every execution fact (partitions, passes, digests, environment) as immutable serializable records, underpinning the bit-identical reproducibility contract.
- **Test infrastructure that defends itself**: `tests/conftest.py` installs a watchdog that cancels a hung `BoundedChunkBuffer` (preventing an infinite-hang defect from masquerading as a pass under mutation), and `process_isolation.py` restarts the interpreter before thread-pool libraries in forked mutation children.

This is, architecturally, an unusually disciplined scientific library: a small closed API, a numerically hardened core, hard reproducibility contracts, and self-enforcing quality gates. The risk areas are concentrated in the *numeric edge behaviour* (incomplete-gamma convergence, extreme-value tails, profile-likelihood root search) and the *scale engine's state-merge correctness* — which is exactly where this audit's reference and statistical-validation tests focus.
