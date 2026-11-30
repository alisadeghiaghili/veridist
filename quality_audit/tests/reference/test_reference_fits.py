"""Independent reference tests: Veridist MLE fits vs scipy, plus the exact CI.

The exponential fit has a closed form (rate = events/total_time) — verified
exactly. For the other five families we compare Veridist's ``fit`` against a
scipy MLE on the *same* sample. For the exact exponential rate CI we compare
``uncertainty(method="exact")`` against the chi-square pivot from scipy.

Sampling is done with numpy's Generator (Veridist's own sampler distribution),
so the data is a well-conditioned draw from the target family; the scipy MLE is
then the independent estimator to compare against.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "utilities"))
from test_helpers import (  # noqa: E402
    aic_bic,
    exponential_chi2_rate_ci,
    fit_scipy_mle,
    wald_positive_ci,
)

from veridist import ExactLifetime, ExactValue, RightCensoredLifetime, fit  # noqa: E402
from veridist.families.results import FitFailure, FitSuccess  # noqa: E402

# (family, canonical params, observation type, seed)
# Data is drawn with Veridist's own sample() so it is a clean draw from the family.
FAMILY_SAMPLES = [
    ("normal", {"mu": 1.0, "sigma": 2.0}, ExactValue, 11),
    ("gamma", {"shape": 2.0, "scale": 3.0}, ExactLifetime, 22),
    ("weibull_min", {"shape": 1.7, "scale": 5.0}, ExactLifetime, 33),
    ("lognormal", {"mu_log": 0.5, "sigma_log": 0.7}, ExactLifetime, 44),
    ("gumbel_right", {"location": 1.0, "scale": 1.5}, ExactValue, 55),
    ("exponential", {"rate": 0.6}, ExactLifetime, 66),
]
N = 500

# Relative tolerance for the MLE agreement: the two estimators use different
# numerics (scipy's optimizer vs Veridist's analytic/Newton), so 1e-4 relative
# is a generous-but-meaningful check of statistical correctness.
FIT_REL_TOL = 1e-4
FIT_ABS_TOL = 1e-3


def _draw(family: str, params: dict, seed: int, n: int) -> np.ndarray:
    from veridist import sample

    rng = np.random.default_rng(seed)
    return np.asarray(sample(family, n, rng=rng, **params), dtype=np.float64)


@pytest.mark.parametrize("family,params,obs_type,seed", FAMILY_SAMPLES,
                         ids=[c[0] for c in FAMILY_SAMPLES])
def test_fit_mle_matches_scipy(family, params, obs_type, seed):
    data = _draw(family, params, seed, N)
    observations = tuple(obs_type(float(v)) for v in data)
    result = fit(family, observations)
    assert isinstance(result, FitSuccess), f"{family} fit did not succeed: {result!r}"
    assert result.converged, f"{family} fit did not converge to an interior optimum"

    ref = fit_scipy_mle(family, data)
    assert set(ref) == set(result.parameters), (
        f"{family}: parameter names differ: scipy={set(ref)} veridist={set(result.parameters)}"
    )
    for name, expected in ref.items():
        got = result.parameters[name]
        assert math.isclose(got, expected, rel_tol=FIT_REL_TOL, abs_tol=FIT_ABS_TOL), (
            f"{family}.{name}: veridist={got!r} scipy={expected!r}"
        )


def test_exponential_fit_is_exact_closed_form():
    """Uncensored exponential MLE: rate == n/sum(x) exactly (to rounding)."""
    values = [1.0, 2.0, 3.5, 4.0, 6.5]
    result = fit("exponential", tuple(ExactLifetime(v) for v in values))
    assert isinstance(result, FitSuccess)
    expected_rate = len(values) / sum(values)
    assert math.isclose(result.parameters["rate"], expected_rate, rel_tol=1e-15, abs_tol=0.0)
    assert math.isclose(result.mean, 1.0 / expected_rate, rel_tol=1e-15, abs_tol=0.0)


def test_exponential_fit_with_censoring_uses_total_time():
    """Censored exponential: rate = events / total_time_on_test (sum of all times)."""
    events = [1.0, 2.0, 3.0]
    censored = [5.0, 7.0]
    observations = tuple(ExactLifetime(v) for v in events) + tuple(
        RightCensoredLifetime(v) for v in censored
    )
    result = fit("exponential", observations)
    assert isinstance(result, FitSuccess)
    total_time = sum(events) + sum(censored)
    expected_rate = len(events) / total_time
    assert math.isclose(result.parameters["rate"], expected_rate, rel_tol=1e-15, abs_tol=0.0)
    assert (result.event_count, result.censored_count, result.observation_count) == (3, 2, 5)


def test_exponential_fit_log_likelihood_closed_form():
    """ll = r*log(rate) - rate*total_time for uncensored exponential data."""
    values = [0.5, 1.5, 2.5]
    result = fit("exponential", tuple(ExactLifetime(v) for v in values))
    assert isinstance(result, FitSuccess)
    r = len(values)
    total_time = sum(values)
    rate = r / total_time
    expected_ll = r * math.log(rate) - rate * total_time
    assert math.isclose(result.log_likelihood, expected_ll, rel_tol=1e-14, abs_tol=1e-15)


def test_empty_sample_is_a_typed_failure():
    result = fit("exponential", ())
    assert isinstance(result, FitFailure)
    assert "EMPTY_SAMPLE" in str(result.code)


def test_all_censored_exponential_has_no_events():
    result = fit("exponential", (RightCensoredLifetime(1.0), RightCensoredLifetime(2.0)))
    assert isinstance(result, FitFailure)
    assert "NO_OBSERVED_EVENTS" in str(result.code)


def test_exponential_exact_ci_matches_chi_square():
    """uncertainty(method='exact') for the rate == scipy chi-square pivot interval."""
    data = _draw("exponential", {"rate": 0.6}, 7, 200)
    result = fit("exponential", tuple(ExactLifetime(float(v)) for v in data))
    assert isinstance(result, FitSuccess)
    unc = result.uncertainty()
    ci = unc.confidence_intervals(level=0.95, method="exact")
    lo, hi = ci["rate"]
    total_time = result.total_time
    events = result.event_count
    ref_lo, ref_hi = exponential_chi2_rate_ci(total_time, events, level=0.95)
    assert math.isclose(lo, ref_lo, rel_tol=1e-7, abs_tol=1e-8), f"exact lo {lo} vs {ref_lo}"
    assert math.isclose(hi, ref_hi, rel_tol=1e-7, abs_tol=1e-8), f"exact hi {hi} vs {ref_hi}"


def test_information_criteria_aic_bic_formulas():
    """inference.information_criteria == the standard AIC/BIC formulas."""
    from veridist.inference import information_criteria

    ll, n, k = -123.456, 50, 2
    ref_aic, ref_bic = aic_bic(ll, n, k)
    got = information_criteria(log_likelihood=ll, sample_size=n, free_parameters=k)
    assert math.isclose(got.aic, ref_aic, rel_tol=1e-14, abs_tol=1e-12)
    assert math.isclose(got.bic, ref_bic, rel_tol=1e-14, abs_tol=1e-12)
    assert got.free_parameters == k


def test_wald_interval_for_positive_param_is_log_scale():
    """The Wald CI for a positive parameter is log-scale (symmetric in log space)."""
    est, se, level = 2.0, 0.1, 0.95
    lo, hi = wald_positive_ci(est, se, level)
    assert lo > 0.0 and hi > 0.0
    z_hi = math.log(hi / est)
    z_lo = math.log(lo / est)
    assert math.isclose(z_hi, -z_lo, rel_tol=1e-9, abs_tol=1e-12)
