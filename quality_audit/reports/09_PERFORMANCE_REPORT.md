# Performance & Scalability Report

## How measured

`quality_audit/scripts/run_benchmarks.py` — all figures below are **real measurements**
from this run on this machine (median of 5 runs, except the scale/GOF cells which use
3 to bound time). Inputs are bounded (≤ 1e6 rows); no uncontrolled stress. Re-run with:

```
py quality_audit/scripts/run_benchmarks.py
```

Environment: numpy 2.4.6, Python 3.13.14, Windows.

## Measured results

### Scalar distribution ops (single point)

| op | median latency |
|---|---:|
| `cdf("weibull_min", …)` | 6.3 µs |
| `cdf("normal", …)` | 3.9 µs |
| `cdf("gamma", …)` | 6.1 µs |
| `logpdf("lognormal", …)` | 98 µs |
| `ppf("gamma", 0.5, …)` | **391 µs** |

`ppf` for gamma is ~60× slower than `cdf` at a single point because the gamma quantile
has no closed form and is found by root-finding. The numpy-kernel families (weibull,
exponential, gumbel) are fast; the Python-wrapped families (gamma, lognormal) are not.

### Array distribution ops

| op | size | median |
|---|---:|---:|
| `cdf("weibull_min", …)` | 1e4 | 0.28 ms |
| `cdf("normal", …)` | 1e4 | 5.0 ms |
| `ppf("gamma", …)` | 1e4 | **3166 ms (≈ 3.2 s)** |
| `cdf("weibull_min", …)` | 1e6 | 31.6 ms |

**Finding P-1 (documented, confirmed):** `ppf` (and, to a lesser extent, `cdf`) for the
Python-wrapped families — `gamma`, `normal`, `lognormal` — are slow on large arrays
because they are evaluated **element by element** rather than vectorized. A 10,000-point
`ppf` for gamma takes ~3.2 s, and a 10⁶-point call would be ~5+ minutes. This is
explicitly documented in KNOWN_LIMITS.md (`SCALAR-FAMILIES`): "the results equal the
scalar path exactly, but large arrays are slow, because numpy has no `erfc` or
incomplete gamma function and Veridist has no scipy runtime dependency." The numbers
here confirm that documentation with a concrete magnitude. The numpy-native families
(weibull, exponential, gumbel) scale linearly and fast (31.6 ms for 1e6).

### In-memory fit (n = 1e5)

| family | median |
|---|---:|
| exponential | 82 ms |
| gamma | 43 ms |
| weibull_min | 555 ms |

The weibull fit is ~7× slower than gamma at the same n because its MLE is the most
ill-conditioned (the shape-parameter root-find). All are sub-second at 1e5.

### Scale fit (out-of-memory path)

| family | size | median |
|---|---:|---:|
| exponential | 1e6 | 33 ms |
| gamma | 1e6 | 73 ms |

The scale engine fits **1,000,000 rows in ~30–75 ms** for the one-pass families, using
sufficient statistics that do not grow with n. Verified real: the scale exponential fit
on 1e6 rows returned `rate = 0.50014` (true rate 0.5) with `converged=True`,
`row_count=1000000`, 10 partitions. Memory is bounded by `max_rows` (the batch cap), not
by the dataset size — this is the engine's core design goal and it holds.

### Refit Monte Carlo GOF (calibration cost)

| cell | median |
|---|---:|
| exponential, n=1e3, 200 replicates | 139 ms |
| `assess_families`, 4 families, 100 replicates each | 1435 ms |

GOF cost scales linearly with `replicates × families × cost-of-one-fit`, as documented.
The 100k-observation cap (`REFIT_MAX_OBSERVATIONS`) is enforced with a typed refusal.

## Summary

- **Strengths**: the scale engine's bounded-memory fits are extremely fast (1e6 rows in
  tens of ms) and genuinely out-of-memory-safe; the numpy-kernel families scale linearly.
- **The one real performance limitation** (P-1) is the per-element evaluation of
  `ppf`/`cdf` for gamma/normal/lognormal on large arrays. It is documented and
  by-design (no scipy dependency), but a user doing vectorized quantile work on these
  families at 1e5+ points will hit a wall. See recommendations (P-1 → Priority 2/3).
- No uncontrolled stress tests were run; all inputs are bounded as required by the
  audit's change-control rules.
