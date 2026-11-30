"""Controlled performance/scalability benchmarks for the Veridist audit.

All measurements are taken on this machine with bounded inputs (no uncontrolled
stress). Every figure reported is a real measurement from this run, not an
estimate. Re-run with:  py quality_audit/scripts/run_benchmarks.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))

from veridist import ExactLifetime, ExactValue, cdf, fit, logpdf, ppf, sample, sf  # noqa: E402
import veridist.scale as scale  # noqa: E402
from veridist.inference import GofStatistic, assess_families, refit_monte_carlo_gof  # noqa: E402

REPEAT = 5


def bench(fn, reps=REPEAT) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main() -> None:
    print("=== Veridist 2.2.1 performance benchmark (this machine) ===")
    print(f"numpy {np.__version__}, Python {sys.version.split()[0]}, median of {REPEAT} runs")
    print()

    print("--- scalar distribution ops (latency) ---")
    print("  cdf weibull_min:     %10.1f ns" % (bench(lambda: cdf("weibull_min", 1.5, shape=1.7, scale=2.0)) * 1e9))
    print("  cdf normal:          %10.1f ns" % (bench(lambda: cdf("normal", 0.5, mu=0.0, sigma=1.0)) * 1e9))
    print("  cdf gamma:           %10.1f ns" % (bench(lambda: cdf("gamma", 1.0, shape=2.0, scale=1.5)) * 1e9))
    print("  ppf gamma:           %10.1f ns" % (bench(lambda: ppf("gamma", 0.5, shape=2.0, scale=1.5)) * 1e9))
    print("  logpdf lognormal:    %10.1f ns" % (bench(lambda: logpdf("lognormal", 1.0, mu_log=0.0, sigma_log=0.6)) * 1e9))
    print()

    print("--- array distribution ops ---")
    x_w = np.linspace(0.1, 10, 10_000)
    x_n = np.linspace(-5, 5, 10_000)
    q_g = np.linspace(0.01, 0.99, 10_000)
    print("  cdf weibull_min n=1e4:  %8.3f ms" % (bench(lambda: cdf("weibull_min", x_w, shape=1.7, scale=2.0)) * 1e3))
    print("  cdf normal    n=1e4:    %8.3f ms" % (bench(lambda: cdf("normal", x_n, mu=0.0, sigma=1.0)) * 1e3))
    print("  ppf gamma     n=1e4:    %8.3f ms" % (bench(lambda: ppf("gamma", q_g, shape=2.0, scale=1.5)) * 1e3))
    print("  cdf weibull_min n=1e6:  %8.3f ms" % (bench(lambda: cdf("weibull_min", np.linspace(0.1, 10, 1_000_000), shape=1.7, scale=2.0)) * 1e3))
    print()

    obs_e = tuple(ExactLifetime(float(v)) for v in np.random.default_rng(0).exponential(2.0, 100_000))
    obs_w = tuple(ExactLifetime(float(v)) for v in np.random.default_rng(0).weibull(1.7, 100_000) * 5.0)
    obs_g = tuple(ExactLifetime(float(v)) for v in np.random.default_rng(0).gamma(2.0, 1.5, 100_000))
    print("--- in-memory fit (n=1e5) ---")
    print("  exponential:  %8.3f ms" % (bench(lambda: fit("exponential", obs_e)) * 1e3))
    print("  weibull_min:  %8.3f ms" % (bench(lambda: fit("weibull_min", obs_w)) * 1e3))
    print("  gamma:        %8.3f ms" % (bench(lambda: fit("gamma", obs_g)) * 1e3))
    print()

    print("--- scale fit (out-of-memory path) ---")
    for n in (1_000_000,):
        x = np.random.default_rng(0).exponential(2.0, n) + 1e-9
        t = bench(lambda: scale.fit(scale.NumpySource(x, partition_rows=100_000), "exponential"), reps=3)
        print("  exponential n=%d: %8.3f ms" % (n, t * 1e3))
    print()

    data = np.random.default_rng(0).exponential(2.0, 1000)
    print("--- refit Monte Carlo GOF (calibration) ---")
    print("  exponential n=1e3, 200 replicates: %8.3f ms"
          % (bench(lambda: refit_monte_carlo_gof(observations=tuple(float(v) for v in data),
                family="exponential", statistics=frozenset({GofStatistic.KS}),
                replicates=200, rng=np.random.default_rng(1)), reps=3) * 1e3))
    print("  assess_families 4 fams, 100 replicates: %8.3f ms"
          % (bench(lambda: assess_families(observations=tuple(float(v) for v in data),
                families=["exponential", "weibull_min", "gamma", "normal"],
                statistic=GofStatistic.AD, replicates=100, rng=np.random.default_rng(1)), reps=3) * 1e3))


if __name__ == "__main__":
    main()
