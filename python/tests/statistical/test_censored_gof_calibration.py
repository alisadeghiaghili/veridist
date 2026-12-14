"""Seeded calibration and power evidence for the censored refit Monte Carlo cell.

**Size.**  For each lifetime family and each cell of a small declared grid,
right-censored datasets are simulated from the family itself with
administrative censoring at the family's own quantile (about 30% of the
lifetimes censored at the 70th percentile), the censored refit Monte Carlo
test is run on each, and the share of datasets rejected at ``alpha = 0.10``
is compared with ``alpha`` within ``TOLERANCE_SES`` binomial standard errors
(``summarize_calibration``).  Both the Kaplan-Meier KS and the tail-weighted
AD discrepancy are calibrated, on the KS and AD cells of the grid.

With ``REPLICATES = 19`` the p-value ``(exceedances + 1) / 20`` is at most
``0.10`` exactly when at most one replicate statistic reaches the observed
one, so a statistic whose null distribution does not depend on the parameters
is rejected with probability exactly ``0.10``.  The censored cell's statistics
are calibrated by their own refit null, so this grid is the evidence for
them; the gamma shape is not a location-scale parameter, so its cells check
the approximation, not exactness.

The grid, the seeds and the sizes are fixed in this file.  The evidence is for
that grid only: it says nothing about other sample sizes, censoring fractions
or parameter values, and a rejection-rate check of this size cannot detect a
small distortion (the tolerance is several binomial standard errors).

**Power.**  Clearly misspecified censored samples are rejected by the
Kaplan-Meier KS statistic at the declared sizes with ``POWER_REPLICATES = 99``
(the p-value ``(exceedances + 1) / 100`` reaches ``alpha = 0.10`` at ten or
fewer exceedances; the uncensored cell's 39 replicates are too coarse at this
level).  Power among lifetime families is pair-dependent: Weibull(shape 3)
data tested as Exponential is the clear cell; Lognormal tested as Exponential
needs the larger declared size because both families are right-skewed.  The
tail-weighted AD discrepancy is size-calibrated on the grid above but less
powerful than KS at the declared sizes — its tail weights amplify the
Kaplan-Meier noise in the censored tails — and KS is the statistic the power
grid declares; ``assess_families`` keeps AD as its default for every sample.
"""

from __future__ import annotations

import unittest

import numpy as np

from veridist import ExactLifetime, RightCensoredLifetime, ppf, sample
from veridist.inference import (
    GofStatistic,
    refit_monte_carlo_gof,
    summarize_calibration,
)

ALPHA = 0.10
REPLICATES = 19
TOLERANCE_SES = 3.5
CENSOR_QUANTILE = 0.7  # administrative censoring at the family's 70th percentile

_EXPONENTIAL = {"rate": 0.5}
_WEIBULL = {"shape": 1.5, "scale": 2.0}
_GAMMA = {"shape": 2.0, "scale": 1.5}
_GAMMA_SHAPE = {"shape": 0.8, "scale": 2.0}
_LOGNORMAL = {"mu_log": 0.5, "sigma_log": 0.8}
_WEIBULL_SHAPE3 = {"shape": 3.0, "scale": 2.0}
_LOGNORMAL_POWER = {"mu_log": 0.0, "sigma_log": 1.0}

# family, parameters, sample size, censoring quantile, statistic, datasets, seed
SIZE_GRID: tuple[tuple[str, dict[str, float], int, float, GofStatistic, int, int], ...] = (
    ("exponential", _EXPONENTIAL, 30, CENSOR_QUANTILE, GofStatistic.KS, 100, 20261201),
    ("exponential", _EXPONENTIAL, 100, CENSOR_QUANTILE, GofStatistic.KS, 60, 20261202),
    ("weibull_min", _WEIBULL, 30, CENSOR_QUANTILE, GofStatistic.KS, 100, 20261203),
    ("weibull_min", _WEIBULL, 100, CENSOR_QUANTILE, GofStatistic.KS, 60, 20261204),
    ("gamma", _GAMMA, 30, CENSOR_QUANTILE, GofStatistic.KS, 100, 20261205),
    ("gamma", _GAMMA, 100, CENSOR_QUANTILE, GofStatistic.KS, 60, 20261206),
    ("lognormal", _LOGNORMAL, 30, CENSOR_QUANTILE, GofStatistic.KS, 100, 20261207),
    ("lognormal", _LOGNORMAL, 100, CENSOR_QUANTILE, GofStatistic.KS, 60, 20261208),
    ("weibull_min", _WEIBULL, 50, CENSOR_QUANTILE, GofStatistic.AD, 100, 20261209),
    ("gamma", _GAMMA, 50, CENSOR_QUANTILE, GofStatistic.AD, 100, 20261210),
    ("weibull_min", _WEIBULL, 50, 0.5, GofStatistic.KS, 100, 20261211),
    ("gamma", _GAMMA_SHAPE, 50, 0.5, GofStatistic.KS, 100, 20261212),
)

# source family, source parameters, family tested, sample size, censoring quantile, seed
POWER_GRID: tuple[tuple[str, dict[str, float], str, int, float, int], ...] = (
    ("weibull_min", _WEIBULL_SHAPE3, "exponential", 100, CENSOR_QUANTILE, 20261302),
    ("lognormal", _LOGNORMAL_POWER, "exponential", 150, CENSOR_QUANTILE, 20261301),
)
POWER_DATASETS = 8
POWER_REPLICATES = 99


def censored_observations(
    family: str,
    parameters: dict[str, float],
    size: int,
    censor_quantile: float,
    rng: np.random.Generator,
) -> list[object]:
    """Simulate lifetimes and censor every one beyond the family's quantile administratively."""

    drawn = sample(family, size, rng=rng, **parameters)
    cutoff = float(ppf(family, censor_quantile, **parameters))
    return [
        ExactLifetime(float(time)) if float(time) <= cutoff else RightCensoredLifetime(cutoff)
        for time in drawn
    ]


def rejection_count(
    family: str,
    parameters: dict[str, float],
    size: int,
    censor_quantile: float,
    statistic: GofStatistic,
    datasets: int,
    seed: int,
) -> tuple[int, int]:
    """Simulate censored datasets from the family and count rejections at ``ALPHA``."""

    rng = np.random.default_rng(seed)
    rejections = 0
    failed = 0
    for _ in range(datasets):
        observations = censored_observations(family, parameters, size, censor_quantile, rng)
        result = refit_monte_carlo_gof(
            observations=observations,
            family=family,
            statistics=frozenset({statistic}),
            replicates=REPLICATES,
            rng=rng,
        )
        failed += result.failed_replicates
        if result.p_values[statistic] <= ALPHA + 1e-12:
            rejections += 1
    return rejections, failed


class CensoredSizeCalibrationTests(unittest.TestCase):
    def test_rejection_rate_matches_the_nominal_level_on_the_declared_grid(self) -> None:
        for family, parameters, size, quantile, statistic, datasets, seed in SIZE_GRID:
            with self.subTest(family=family, n=size, q=quantile, statistic=statistic.value):
                rejections, failed = rejection_count(
                    family, parameters, size, quantile, statistic, datasets, seed
                )
                summary = summarize_calibration(
                    rejections=rejections, replicates=datasets, nominal_alpha=ALPHA
                )
                self.assertEqual(summary.scope, "declared_grid_only")
                self.assertEqual(failed, 0, "refits of well-behaved censored samples must not fail")
                deviation = abs(summary.rejection_rate - ALPHA)
                self.assertLessEqual(
                    deviation,
                    TOLERANCE_SES * summary.standard_error,
                    f"{family} n={size} q={quantile} {statistic.value}: "
                    f"rejected {rejections} of {datasets} at alpha={ALPHA}",
                )


class CensoredPowerTests(unittest.TestCase):
    def test_clearly_misspecified_censored_samples_are_rejected(self) -> None:
        for source, parameters, tested, size, quantile, seed in POWER_GRID:
            with self.subTest(source=source, tested=tested, n=size):
                rng = np.random.default_rng(seed)
                p_values: list[float] = []
                for _ in range(POWER_DATASETS):
                    observations = censored_observations(
                        source, parameters, size, quantile, rng
                    )
                    result = refit_monte_carlo_gof(
                        observations=observations,
                        family=tested,
                        statistics=frozenset({GofStatistic.KS}),
                        replicates=POWER_REPLICATES,
                        rng=rng,
                    )
                    p_values.append(result.p_values[GofStatistic.KS])
                self.assertTrue(
                    all(value <= ALPHA for value in p_values),
                    f"{source} censored data tested as {tested} was not always rejected: "
                    f"{p_values}",
                )


if __name__ == "__main__":
    unittest.main()
