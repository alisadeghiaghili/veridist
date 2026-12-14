"""Before/after benchmark for the issue #132 array kernels (ADR-0025).

Measures array ``cdf``, ``sf`` and ``ppf`` for the families issue #132 tracks
(gamma, normal, lognormal) plus the closed-form Weibull-minimum reference, at
the sizes the issue's acceptance criteria name (10,000 / 100,000 / 1,000,000
points), and prints wall time per call.  Inputs are deterministic (a fixed
seed), so runs are comparable across machines and revisions.

Usage::

    python tools/bench_array_kernels.py [--sizes 10000 100000 1000000]
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from veridist.statistics.distributions import cdf, ppf, sf


def _draw(size: int, rng: np.random.Generator) -> dict[str, Any]:
    """One deterministic draw of every operand the benchmark uses."""

    return {
        "x_gamma": rng.uniform(0.1, 5.0, size),
        "q": rng.uniform(0.01, 0.99, size),
        "x_normal": rng.uniform(-3.0, 3.0, size),
        "x_lognormal": rng.uniform(0.1, 5.0, size),
    }


#: (label, family, operation, arguments-from-draw); parameters are fixed.
_BENCH: tuple[tuple[str, str, str, str], ...] = (
    ("gamma", "cdf", "x_gamma"),
    ("gamma", "sf", "x_gamma"),
    ("gamma", "ppf", "q"),
    ("normal", "cdf", "x_normal"),
    ("normal", "sf", "x_normal"),
    ("normal", "ppf", "q"),
    ("lognormal", "cdf", "x_lognormal"),
    ("lognormal", "sf", "x_lognormal"),
    ("lognormal", "ppf", "q"),
    ("weibull_min", "cdf", "x_gamma"),
)
_FUNCTIONS = {"cdf": cdf, "sf": sf, "ppf": ppf}
_PARAMETERS = {
    "gamma": {"shape": 2.0, "scale": 1.0},
    "normal": {"mu": 0.0, "sigma": 1.0},
    "lognormal": {"mu_log": 0.0, "sigma_log": 1.0},
    "weibull_min": {"shape": 1.5, "scale": 1.0},
}


def _run_once(family: str, operation: str, argument: Any) -> None:
    _FUNCTIONS[operation](family, argument, **_PARAMETERS[family])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[10_000, 100_000, 1_000_000],
        help="point counts to benchmark",
    )
    parser.add_argument("--seed", type=int, default=20261214, help="input seed")
    parser.add_argument(
        "--repeats", type=int, default=1, help="runs per (size, case); the minimum is reported"
    )
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    print(f"{'family':<12} {'op':<4} {'size':>9} {'time ms':>12} {'us/point':>10}")
    for size in args.sizes:
        draws = _draw(size, rng)
        for family, operation, operand in _BENCH:
            times = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                _run_once(family, operation, draws[operand])
                times.append(time.perf_counter() - start)
            best = min(times)
            per_point = best / size * 1e6
            print(f"{family:<12} {operation:<4} {size:>9} {best * 1000:>12.1f} {per_point:>10.2f}")


if __name__ == "__main__":
    main()